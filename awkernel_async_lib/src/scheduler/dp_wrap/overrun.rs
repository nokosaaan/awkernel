//! With [`NODE_SLOTS`](super::NODE_SLOTS): finding a CPU for a ready node
//! that overruns while it waits.
//!
//! A ready node normally waits for its own slot, and the CPU holding that
//! slot takes it. A node whose slots have all passed (it has *overrun*, see
//! `super::overrun_at`) runs only in no-DAG slots instead. Nothing happens on
//! any CPU at the moment a waiting node overruns, so an idle CPU already in
//! a no-DAG slot would not notice it. The primary CPU does not wake
//! DAG-pool CPUs for per-node slots (`task::wake_workers`), so this module
//! does, with three rules:
//!
//! 1. A timer ([`TimerRequestId::OverrunCheck`], on whichever CPU found the
//!    deadline) runs at the earliest known overrun time and wakes one idle
//!    CPU in a no-DAG slot.
//! 2. That CPU takes one overrun node. While more are left it wakes another
//!    such CPU; for the rest it arms the timer again.
//! 3. A CPU that was woken may enter a DAG's slot before it looks. A CPU
//!    leaving a no-DAG slot therefore passes an unanswered wake-up on
//!    ([`pass_on`]).
//!
//! If no CPU is idle in a no-DAG slot, nothing is lost: a CPU that enters
//! one, or finishes a node in one, looks at the ready nodes anyway, and that
//! look arms the timer for the nodes it leaves.
//!
//! The timer callback runs in interrupt context: it takes no lock and does
//! not allocate.

use super::{entitlement_of, in_dagfluid_pool};
use crate::task::get_task_running;
use alloc::boxed::Box;
use array_macro::array;
use awkernel_lib::{
    cpu::NUM_MAX_CPU,
    interrupt::InterruptGuard,
    time::Instant,
    timer::{self, TimerRequestId},
};
use core::{
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::Duration,
};

/// "No time" in [`ARMED`] and [`DEFERRED`].
const NEVER: u64 = u64::MAX;

/// How soon to look again at a node whose overrun time is not known yet
/// (its DAG has no release and no release origin).
const UNKNOWN_RETRY: Duration = Duration::from_millis(1);

/// The earliest overrun time (uptime, ns) some CPU's timer is armed for.
static ARMED: AtomicU64 = AtomicU64::new(NEVER);

/// Per CPU: a time to arm once the scheduler's locks are released (see
/// [`defer`]).
static DEFERRED: [AtomicU64; NUM_MAX_CPU] = array![_ => AtomicU64::new(NEVER); NUM_MAX_CPU];

/// A CPU was woken for an overrun node and no CPU has looked since.
static UNANSWERED: AtomicBool = AtomicBool::new(false);

/// What a look at the ready nodes found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Scan {
    /// Ready nodes that have overrun.
    pub(super) overdue: usize,
    /// When the next of the other ready nodes overruns.
    pub(super) next: Option<Instant>,
}

impl Scan {
    /// Count one ready node, given its overrun time (`None`: not known).
    /// Returns whether it has overrun at `now`.
    pub(super) fn add(&mut self, overrun_at: Option<Instant>, now: Instant) -> bool {
        if overrun_at.is_some_and(|at| at <= now) {
            self.overdue = self.overdue.saturating_add(1);
            return true;
        }
        let at = overrun_at.unwrap_or(now + UNKNOWN_RETRY);
        self.next = Some(self.next.map_or(at, |next| next.min(at)));
        false
    }
}

/// What to do about an overrun time `at`, while `armed` is [`ARMED`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArmDecision {
    /// An earlier time is armed; the look it causes covers `at`.
    Covered,
    Arm,
    /// The armed time has passed but its callback has not run yet. Arming
    /// may replace that request on this CPU, so do its work as well.
    ArmAndWake,
}

fn arm_decision(armed: u64, at: u64, now: u64) -> ArmDecision {
    if armed <= now {
        ArmDecision::ArmAndWake
    } else if at < armed {
        ArmDecision::Arm
    } else {
        ArmDecision::Covered
    }
}

fn nanos(at: Instant) -> u64 {
    u64::try_from(at.uptime().as_nanos()).unwrap_or(NEVER)
}

/// Make sure an idle CPU looks at the ready nodes at `at`. Call it without
/// the scheduler's locks: `timer::request_at` runs callbacks that are due.
pub(super) fn arm(at: Instant) {
    // Stay on this CPU, and do not get preempted between publishing the
    // time and arming it.
    let _guard = InterruptGuard::new();
    let at_ns = nanos(at);
    let mut armed = ARMED.load(Ordering::Acquire);
    let decision = loop {
        let decision = arm_decision(armed, at_ns, nanos(Instant::now()));
        if decision == ArmDecision::Covered {
            return;
        }
        match ARMED.compare_exchange_weak(armed, at_ns, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break decision,
            Err(current) => armed = current,
        }
    };
    timer::request_at(TimerRequestId::OverrunCheck, at);
    if decision == ArmDecision::ArmAndWake {
        wake_idle_cpu();
    }
}

/// Whether some CPU is already being woken for the nodes overrun at `now`:
/// one was asked and has not looked yet, or the timer is due. A look that
/// finds an overrun node then only came first; the wake-up was not missed.
pub(super) fn wake_under_way(now: Instant) -> bool {
    UNANSWERED.load(Ordering::Relaxed) || ARMED.load(Ordering::Relaxed) <= nanos(now)
}

/// Handle what a look on `cpu_id` left behind: wake another CPU if overrun
/// nodes are left (`taken`: this CPU takes one of them), and remember the
/// next overrun time for [`arm_deferred`]. Callable with the scheduler's
/// locks held.
pub(super) fn after_look(cpu_id: usize, scan: Scan, taken: bool) {
    UNANSWERED.store(false, Ordering::SeqCst);
    if scan.overdue > usize::from(taken) {
        wake_idle_cpu();
    }
    if let (Some(next), Some(deferred)) = (scan.next, DEFERRED.get(cpu_id)) {
        deferred.fetch_min(nanos(next), Ordering::Relaxed);
    }
}

/// Arm the timer for what [`after_look`] remembered on this CPU. Call it
/// after the scheduler's locks are released and the CPU's running task is
/// set, so that a switch point that is due now sees the final decision.
pub(crate) fn arm_deferred() {
    let Some(deferred) = DEFERRED.get(awkernel_lib::cpu::cpu_id()) else {
        return;
    };
    if deferred.load(Ordering::Relaxed) == NEVER {
        return;
    }
    let at = deferred.swap(NEVER, Ordering::Relaxed);
    if at != NEVER {
        arm(Instant::zero() + Duration::from_nanos(at));
    }
}

/// Wake one idle DAG-Fluid CPU in a no-DAG slot, if there is one. Takes no
/// lock.
pub(super) fn wake_idle_cpu() {
    // Before reading the slots: a CPU leaving its no-DAG slot stores the new
    // slot first and then reads this flag (`pass_on`), so either it is
    // skipped here or it sees the flag.
    UNANSWERED.swap(true, Ordering::SeqCst);
    core::sync::atomic::fence(Ordering::SeqCst);
    let idle = (1..awkernel_lib::cpu::num_cpu()).find(|&cpu| {
        in_dagfluid_pool(cpu) && entitlement_of(cpu).is_none() && get_task_running(cpu).task_id == 0
    });
    if let Some(cpu) = idle {
        super::wake_pool_cpu(cpu);
    }
}

/// The calling CPU has just left a no-DAG slot: if it, or another CPU, was
/// woken for an overrun node and has not looked yet, wake one that can still
/// take it. Interrupt context, no lock.
pub(super) fn pass_on() {
    core::sync::atomic::fence(Ordering::SeqCst);
    if UNANSWERED.load(Ordering::SeqCst) {
        wake_idle_cpu();
    }
}

/// The `OverrunCheck` timer callback.
fn on_overrun_check() {
    ARMED.store(NEVER, Ordering::Release);
    wake_idle_cpu();
}

/// Register the timer callback (`dp_switch::install`).
pub(super) fn install() {
    timer::register_timer_callback(TimerRequestId::OverrunCheck, Box::new(on_overrun_check));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at_us(us: u64) -> Instant {
        Instant::zero() + Duration::from_micros(us)
    }

    #[test]
    fn scan_counts_overdue_nodes_and_keeps_the_earliest_other_one() {
        let mut scan = Scan::default();
        let now = at_us(100);
        assert!(!scan.add(Some(at_us(300)), now));
        assert!(scan.add(Some(at_us(50)), now));
        assert!(!scan.add(Some(at_us(200)), now));
        // Exactly at its time a node has overrun: the timer fires then, and
        // a look that disagreed would arm it again for the same time.
        assert!(scan.add(Some(now), now));
        assert_eq!(
            scan,
            Scan {
                overdue: 2,
                next: Some(at_us(200))
            }
        );
    }

    #[test]
    fn a_node_with_an_unknown_time_is_looked_at_again_soon() {
        let mut scan = Scan::default();
        let now = at_us(100);
        assert!(!scan.add(None, now));
        assert!(!scan.add(Some(at_us(50_000)), now));
        assert_eq!(scan.overdue, 0);
        assert_eq!(scan.next, Some(now + UNKNOWN_RETRY));
    }

    #[test]
    fn only_an_earlier_time_is_armed() {
        assert_eq!(arm_decision(NEVER, 500, 100), ArmDecision::Arm);
        assert_eq!(arm_decision(500, 400, 100), ArmDecision::Arm);
        assert_eq!(arm_decision(400, 400, 100), ArmDecision::Covered);
        assert_eq!(arm_decision(400, 500, 100), ArmDecision::Covered);
        // The time to arm may itself have passed already.
        assert_eq!(arm_decision(400, 50, 100), ArmDecision::Arm);
    }

    #[test]
    fn a_due_time_never_blocks_a_later_one() {
        assert_eq!(arm_decision(100, 500, 100), ArmDecision::ArmAndWake);
        assert_eq!(arm_decision(90, 500, 100), ArmDecision::ArmAndWake);
    }
}
