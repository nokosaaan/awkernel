//! Per-core switching for DAG-Fluid (方式B, Step 3): each DAG-pool CPU's own
//! `DpSwitch` timer applies the next entry of its switch table
//! ([`super::switch_table`]) and, when that takes the CPU away from the DAG
//! it is running, hands the actual context switch to the existing
//! preemption path through a preemption IPI to itself.
//!
//! # Who does what
//! - [`on_dp_switch`] (the `DpSwitch` timer callback, interrupt context,
//!   own CPU): consumes the due entries, stores the new DAG into
//!   `ENTITLEMENT`, re-arms the timer for the next entry, and if a task of
//!   another DAG is running, marks the CPU dirty and sends IPI 255 to
//!   itself. Only atomics and the timer multiplexer's own lock are touched:
//!   taking DAG or task locks from the timer interrupt stopped later timers
//!   from firing before (the earlier DP-boundary tracker hit this, 09-17).
//! - [`prepare_preemption_on_cpu`] (start of `do_preemption`, the IPI 255
//!   path): if the CPU is dirty, picks the successor from the entitled DAG's
//!   ready queue and queues it as a preemption-pending task.
//! - [`take_rotation`] (inside `do_preemption`): lets that successor
//!   preempt the running task even without a higher priority. DP-Wrap
//!   gives CPU time by rate, not by priority, so a node of the newly
//!   entitled DAG must win even if its deadline is later -- the same kind
//!   of exception the PrioritizedRR quantum already gets there.
//!
//! # Per-node slots (the `dagfluid_node` feature)
//! A switch then stores the entry's node slot along with its DAG
//! (`set_node_slot`), and the successor is that node only, if it is ready
//! and on the slot's job (`DpWrapData::take_node`). Switching between two
//! nodes of the same DAG preempts too. A node that becomes ready during its
//! own slot is not dispatched by priority: `DpWrapScheduler::wake_task`
//! calls [`nudge_cpu`] on the CPU holding the slot, which then takes the
//! same path as a switch.
//!
//! When the slot's node is not ready (not woken yet, still on an earlier
//! or already past this job, or running on another CPU) and another
//! DAG-Fluid node runs on the CPU, that node is stopped and the slot is
//! left empty: the successor is the CPU's placeholder task
//! (`dp_wrap::spawn_placeholders`), which does nothing, so the CPU idles
//! until the slot's node is woken (and nudged) or the next switch point.
//! The stopped node goes back to the ready nodes when the placeholder's
//! thread starts (`re_schedule`), and runs again in a later slot of its own.
//!
//! A node that has overrun (every slot of its job has passed, unfinished)
//! runs only in no-DAG slots: there the CPU takes the overrun ready node
//! with the earliest deadline (`DpWrapData::take_overrun`). A node still
//! running when its CPU switches to a no-DAG slot keeps it only if it has
//! overrun; otherwise it gives the CPU to an overrun node or is stopped.
//!
//! # Starting and restarting a CPU's plan
//! A CPU arms its own timer (`timer::request_at` only arms the calling
//! CPU), so the planner, which runs elsewhere, cannot. After publishing the
//! first plan, or a plan for a CPU whose plan had run out, the planner
//! calls [`kick_cpu`]: IPI 255 always reaches the CPU, running a task or
//! not, and [`prepare_preemption_on_cpu`] then polls the table and arms the
//! timer. From then on the CPU keeps itself armed.

use super::{set_node_slot, switch_table, ENTITLEMENT, NODE_SLOTS, NO_DAG};
use crate::task::{get_current_task, request_preemption};
use alloc::boxed::Box;
use array_macro::array;
use awkernel_lib::{
    cpu::NUM_MAX_CPU,
    time::Instant,
    timer::{self, TimerRequestId},
};
use core::sync::atomic::{AtomicBool, Ordering};

#[cfg(not(feature = "no_preempt"))]
pub(crate) use preemption_side::{prepare_preemption_on_cpu, take_rotation};

/// Set by the timer callback when the CPU's entitlement moved away from the
/// DAG of the task it may be running; cleared by
/// [`prepare_preemption_on_cpu`].
static ENTITLEMENT_DIRTY: [AtomicBool; NUM_MAX_CPU] =
    array![_ => AtomicBool::new(false); NUM_MAX_CPU];

/// Set by [`kick_cpu`]: poll the switch table and arm the timer on the next
/// IPI 255.
static KICK: [AtomicBool; NUM_MAX_CPU] = array![_ => AtomicBool::new(false); NUM_MAX_CPU];

/// Set by [`kick_cpu_replace`]: on the next IPI 255, drop the rest of the
/// current plane and move to the newest one before polling.
static REPLACE: [AtomicBool; NUM_MAX_CPU] = array![_ => AtomicBool::new(false); NUM_MAX_CPU];

/// What an entitlement change means for the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwitchAction {
    /// Same DAG, or nothing newly entitled to switch to.
    Nothing,
    /// The CPU is idle; its run loop picks the new DAG up by itself.
    PickUpWhenIdle,
    /// A task may be running for another DAG: preempt it.
    Preempt,
}

/// `old`/`new` are the CPU's owner before and after (`None`: no DAG): the
/// DAG, or with [`NODE_SLOTS`] the DAG and node slot.
fn switch_action<T: PartialEq>(old: Option<T>, new: Option<T>, running: bool) -> SwitchAction {
    if old == new || new.is_none() {
        // With nothing newly entitled there is no successor to switch to;
        // a running node of the old DAG keeps the CPU until it yields.
        SwitchAction::Nothing
    } else if running {
        SwitchAction::Preempt
    } else {
        SwitchAction::PickUpWhenIdle
    }
}

/// Store `new` as `cpu_id`'s entitlement (with its node slot, if any) and
/// return the previous DAG and what the change means. For
/// [`SwitchAction::Preempt`] the CPU has been marked dirty.
fn apply_due(
    cpu_id: usize,
    new: Option<u32>,
    node: Option<switch_table::NodeSlot>,
) -> (Option<u32>, SwitchAction) {
    let Some(slot) = ENTITLEMENT.get(cpu_id) else {
        return (None, SwitchAction::Nothing);
    };
    let old_node = super::node_slot_of(cpu_id);
    let node = if NODE_SLOTS { node } else { None };
    set_node_slot(cpu_id, node);
    let old = slot.swap(new.unwrap_or(NO_DAG), Ordering::AcqRel);
    let old = (old != NO_DAG).then_some(old);
    let running = get_current_task(cpu_id).is_some();
    let mut action = switch_action(
        old.map(|dag_id| (dag_id, old_node)),
        new.map(|dag_id| (dag_id, node)),
        running,
    );
    if NODE_SLOTS && new.is_none() && old.is_some() && running {
        // A no-DAG slot belongs to overrun nodes only: the IPI 255 path
        // decides whether the running node may stay (`no_dag_successor`).
        action = SwitchAction::Preempt;
    }
    if action == SwitchAction::Preempt {
        if let Some(dirty) = ENTITLEMENT_DIRTY.get(cpu_id) {
            dirty.store(true, Ordering::Release);
        }
    }
    (old, action)
}

/// Apply every entry of `cpu_id`'s switch table due at `now`, then arm the
/// timer for the next one. Returns true if a preemption is needed. Must
/// run on `cpu_id`.
fn service_switch_table(cpu_id: usize, now: Instant) -> bool {
    let Ok(result) = switch_table::poll_due_switch(cpu_id, now) else {
        return false;
    };
    // Apply before arming: arming a time that has already passed fires the
    // callback again right here, and that later entry must win.
    let need_preemption = result.due.is_some_and(|due| {
        let (old, action) = apply_due(cpu_id, due.dag_id, due.node);
        if NODE_SLOTS && old.is_none() && due.dag_id.is_some() {
            super::overrun::pass_on();
        }
        let path = match action {
            SwitchAction::Preempt => measure::PREEMPT,
            SwitchAction::PickUpWhenIdle => measure::IDLE,
            SwitchAction::Nothing if due.dag_id.is_none() && old.is_some() => measure::TO_NONE,
            SwitchAction::Nothing => measure::SAME,
        };
        measure::begin(cpu_id, due.at, now, old, due.dag_id, path, result.skipped);
        if NODE_SLOTS {
            super::slot_measure::begin(cpu_id, due.at, due.dag_id, due.node, result.skipped);
        }
        action == SwitchAction::Preempt
    });
    if let Some(next) = result.next_at {
        timer::request_at(TimerRequestId::DpSwitch, next);
    }
    if NODE_SLOTS && result.due.is_some() && get_current_task(cpu_id).is_none() {
        // Idle: the run loop must look at the new slot (a no-DAG one too:
        // overrun nodes run there). It may be past its last look and about
        // to halt, and nobody else wakes it for a slot that has started.
        awkernel_lib::cpu::skip_sleep();
    }
    need_preemption
}

/// The `DpSwitch` timer callback. Interrupt context, own CPU only.
fn on_dp_switch() {
    let cpu_id = awkernel_lib::cpu::cpu_id();
    if service_switch_table(cpu_id, Instant::now()) {
        // The IPI is the normal path; the request flag makes the next
        // voluntary preemption point catch it if the IPI were lost.
        request_preemption(cpu_id);
        let preempt_irq = awkernel_lib::interrupt::get_preempt_irq();
        awkernel_lib::interrupt::send_ipi(preempt_irq, cpu_id as u32);
    }
}

/// Register [`on_dp_switch`] as the `DpSwitch` timer callback (and the one
/// of [`super::overrun`]). Call once at boot, before any plan is published.
pub fn install() {
    super::overrun::install();
    timer::register_timer_callback(TimerRequestId::DpSwitch, Box::new(on_dp_switch));
}

/// Planner side: make `cpu_id` poll its switch table and arm its timer
/// (after its first plan, or after its plan had run out).
pub fn kick_cpu(cpu_id: usize) {
    let Some(kick) = KICK.get(cpu_id) else {
        return;
    };
    kick.store(true, Ordering::Release);
    let preempt_irq = awkernel_lib::interrupt::get_preempt_irq();
    awkernel_lib::interrupt::send_ipi(preempt_irq, cpu_id as u32);
}

/// Four timestamps for every applied switch point (方式B, Step 5): the
/// scheduled time, the handler entry, the successor being decided, and the
/// successor's first execution slice starting. Recorded only while the
/// trace (`task::perf::timeline`) is recording, and dumped with it as `TRACE_DPSW`
/// lines.
///
/// Each CPU keeps one in-progress record. The `DpSwitch` handler opens it
/// ([`begin`]); the IPI 255 path or the idle run loop fills in the decided
/// successor ([`decided`]); the successor's first `TRACE_EV` start closes it
/// ([`note_task_start`]). A record still open when the next switch arrives
/// is closed without a start time. All of this runs on the CPU itself.
pub(crate) mod measure {
    pub(crate) use imp::*;

    #[cfg(feature = "perf_timeline")]
    mod imp {
        use crate::task::perf::timeline::{self as trace, DpSwitchEvent};
        pub(crate) use crate::task::perf::timeline::{
            DPSW_IDLE as IDLE, DPSW_PREEMPT as PREEMPT, DPSW_SAME as SAME, DPSW_TO_NONE as TO_NONE,
        };
        // Used only by the preemption path (absent with `no_preempt`).
        #[cfg_attr(feature = "no_preempt", allow(unused_imports))]
        pub(crate) use crate::task::perf::timeline::{
            DPSW_NO_SUCCESSOR as NO_SUCCESSOR, DPSW_STOP as STOP,
        };
        use array_macro::array;
        use awkernel_lib::{cpu::NUM_MAX_CPU, interrupt::InterruptGuard, time::Instant};
        use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};

        /// `u32::MAX`: no DAG (same encoding as `DpSwitchEvent`).
        const NONE: u32 = u32::MAX;

        struct Pending {
            open: AtomicBool,
            scheduled: AtomicU64,
            handler: AtomicU64,
            decided: AtomicU64,
            from: AtomicU32,
            to: AtomicU32,
            path: AtomicU8,
            skipped: AtomicU32,
            /// The successor task whose start closes the record (0: none yet).
            task: AtomicU32,
            /// [`mark`]'s points, indexed by [`ENTERED`]/[`WAKE_LOCK`]/[`DATA_LOCK`]/
            /// [`PRE_LOCK`].
            points: [AtomicU64; 4],
        }

        impl Pending {
            const fn new() -> Self {
                Self {
                    open: AtomicBool::new(false),
                    scheduled: AtomicU64::new(0),
                    handler: AtomicU64::new(0),
                    decided: AtomicU64::new(0),
                    from: AtomicU32::new(NONE),
                    to: AtomicU32::new(NONE),
                    path: AtomicU8::new(0),
                    skipped: AtomicU32::new(0),
                    task: AtomicU32::new(0),
                    points: [
                        AtomicU64::new(0),
                        AtomicU64::new(0),
                        AtomicU64::new(0),
                        AtomicU64::new(0),
                    ],
                }
            }
        }

        static PENDING: [Pending; NUM_MAX_CPU] = array![_ => Pending::new(); NUM_MAX_CPU];

        fn ns(t: Instant) -> u64 {
            u64::try_from(t.uptime().as_nanos()).unwrap_or(u64::MAX)
        }

        fn close(p: &Pending, started_ns: u64) {
            if !p.open.swap(false, Ordering::Relaxed) {
                return;
            }
            trace::record_dp_switch(DpSwitchEvent {
                scheduled_ns: p.scheduled.load(Ordering::Relaxed),
                handler_ns: p.handler.load(Ordering::Relaxed),
                decided_ns: p.decided.load(Ordering::Relaxed),
                started_ns,
                from_dag: p.from.load(Ordering::Relaxed),
                to_dag: p.to.load(Ordering::Relaxed),
                path: p.path.load(Ordering::Relaxed),
                skipped: p.skipped.load(Ordering::Relaxed),
                entered_ns: p.points[ENTERED].load(Ordering::Relaxed),
                wake_lock_ns: p.points[WAKE_LOCK].load(Ordering::Relaxed),
                data_lock_ns: p.points[DATA_LOCK].load(Ordering::Relaxed),
                pre_lock_ns: p.points[PRE_LOCK].load(Ordering::Relaxed),
            });
        }

        /// Open a record for a switch applied by the handler at `handler`.
        /// Paths other than [`PREEMPT`]/[`IDLE`] are complete right away.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn begin(
            cpu_id: usize,
            scheduled: Instant,
            handler: Instant,
            from: Option<u32>,
            to: Option<u32>,
            path: u8,
            skipped: u32,
        ) {
            if !trace::is_enabled() {
                return;
            }
            let Some(p) = PENDING.get(cpu_id) else {
                return;
            };
            close(p, 0);
            p.scheduled.store(ns(scheduled), Ordering::Relaxed);
            p.handler.store(ns(handler), Ordering::Relaxed);
            p.decided.store(0, Ordering::Relaxed);
            p.from.store(from.unwrap_or(NONE), Ordering::Relaxed);
            p.to.store(to.unwrap_or(NONE), Ordering::Relaxed);
            p.path.store(path, Ordering::Relaxed);
            p.skipped.store(skipped, Ordering::Relaxed);
            p.task.store(0, Ordering::Relaxed);
            for point in &p.points {
                point.store(0, Ordering::Relaxed);
            }
            p.open.store(true, Ordering::Relaxed);
            if path != PREEMPT && path != IDLE {
                close(p, 0);
            }
        }

        /// The successor `task_id` was decided now (first decision only).
        pub(crate) fn decided(cpu_id: usize, task_id: u32) {
            let Some(p) = PENDING.get(cpu_id) else {
                return;
            };
            if p.open.load(Ordering::Relaxed) && p.task.load(Ordering::Relaxed) == 0 {
                p.decided.store(ns(Instant::now()), Ordering::Relaxed);
                p.task.store(task_id, Ordering::Relaxed);
            }
        }

        /// The successor search started: the IPI 255 path entered
        /// `prepare_preemption_on_cpu`, or the idle run loop entered
        /// `get_next_task`.
        pub(crate) const ENTERED: usize = 0;
        /// `GLOBAL_WAKE_GET_MUTEX` was acquired for the search.
        pub(crate) const WAKE_LOCK: usize = 1;
        /// The `DpWrap` scheduler's lock was acquired for the search.
        pub(crate) const DATA_LOCK: usize = 2;
        /// About to take `GLOBAL_WAKE_GET_MUTEX` for the search: the time
        /// from here to [`WAKE_LOCK`] is the wait for that lock alone.
        pub(crate) const PRE_LOCK: usize = 3;

        /// Note that the open record's successor search reached `point` now.
        /// Only the first time per record, and only until the successor is
        /// decided, so calls from unrelated searches before or after do not
        /// overwrite it. Atomics only: safe in interrupt context and cheap on
        /// the run loop's hot path when no record is open.
        pub(crate) fn mark(cpu_id: usize, point: usize) {
            let Some(p) = PENDING.get(cpu_id) else {
                return;
            };
            if !p.open.load(Ordering::Relaxed) || p.task.load(Ordering::Relaxed) != 0 {
                return;
            }
            if let Some(slot) = p.points.get(point) {
                if slot.load(Ordering::Relaxed) == 0 {
                    slot.store(ns(Instant::now()), Ordering::Relaxed);
                }
            }
        }

        /// Change the open record's path (it stays open).
        #[cfg_attr(feature = "no_preempt", allow(dead_code))]
        pub(crate) fn set_path(cpu_id: usize, path: u8) {
            if let Some(p) = PENDING.get(cpu_id) {
                if p.open.load(Ordering::Relaxed) {
                    p.path.store(path, Ordering::Relaxed);
                }
            }
        }

        /// Close the open record with `path`, without a start time.
        #[cfg_attr(feature = "no_preempt", allow(dead_code))]
        pub(crate) fn finish(cpu_id: usize, path: u8) {
            if let Some(p) = PENDING.get(cpu_id) {
                if p.open.load(Ordering::Relaxed) {
                    p.path.store(path, Ordering::Relaxed);
                    close(p, 0);
                }
            }
        }

        /// Called when `task_id` starts an execution slice on `cpu_id`
        /// (`task::perf::timeline::record`): closes the record if it is the decided
        /// successor.
        pub(crate) fn note_task_start(cpu_id: usize, task_id: u32) {
            // The handler may open a new record on this CPU at any moment.
            let _guard = InterruptGuard::new();
            let Some(p) = PENDING.get(cpu_id) else {
                return;
            };
            if p.open.load(Ordering::Relaxed) && p.task.load(Ordering::Relaxed) == task_id {
                close(p, ns(Instant::now()));
            }
        }
    }

    /// Without `perf_timeline` there is no timeline to record into.
    #[cfg(not(feature = "perf_timeline"))]
    mod imp {
        use awkernel_lib::time::Instant;

        pub(crate) const PREEMPT: u8 = 0;
        pub(crate) const IDLE: u8 = 1;
        pub(crate) const SAME: u8 = 2;
        pub(crate) const TO_NONE: u8 = 3;
        #[cfg_attr(feature = "no_preempt", allow(dead_code))]
        pub(crate) const NO_SUCCESSOR: u8 = 4;
        #[cfg_attr(feature = "no_preempt", allow(dead_code))]
        pub(crate) const STOP: u8 = 5;

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn begin(
            _cpu_id: usize,
            _scheduled: Instant,
            _handler: Instant,
            _from: Option<u32>,
            _to: Option<u32>,
            _path: u8,
            _skipped: u32,
        ) {
        }
        pub(crate) fn decided(_cpu_id: usize, _task_id: u32) {}
        pub(crate) const ENTERED: usize = 0;
        pub(crate) const WAKE_LOCK: usize = 1;
        pub(crate) const DATA_LOCK: usize = 2;
        pub(crate) const PRE_LOCK: usize = 3;
        pub(crate) fn mark(_cpu_id: usize, _point: usize) {}
        #[cfg_attr(feature = "no_preempt", allow(dead_code))]
        pub(crate) fn set_path(_cpu_id: usize, _path: u8) {}
        #[cfg_attr(feature = "no_preempt", allow(dead_code))]
        pub(crate) fn finish(_cpu_id: usize, _path: u8) {}
    }
}

/// With [`NODE_SLOTS`]: `cpu_id`'s slot node just became ready while the
/// CPU runs something else. Mark the CPU dirty and send it IPI 255, so it
/// re-checks its own slot and switches to the node (the same path as a
/// switch point). Callable from any CPU.
pub(crate) fn nudge_cpu(cpu_id: usize) {
    let Some(dirty) = ENTITLEMENT_DIRTY.get(cpu_id) else {
        return;
    };
    dirty.store(true, Ordering::Release);
    request_preemption(cpu_id);
    let preempt_irq = awkernel_lib::interrupt::get_preempt_irq();
    awkernel_lib::interrupt::send_ipi(preempt_irq, cpu_id as u32);
}

/// Planner side, event-driven (③): like [`kick_cpu`], but the CPU first
/// replaces the rest of its current plane with the newest published one.
pub fn kick_cpu_replace(cpu_id: usize) {
    if let Some(replace) = REPLACE.get(cpu_id) {
        replace.store(true, Ordering::Release);
    }
    kick_cpu(cpu_id);
}

/// The parts that only exist with preemption (`do_preemption` is compiled
/// out under `no_preempt`, e.g. the `std` build).
#[cfg(not(feature = "no_preempt"))]
mod preemption_side {
    use super::{
        super::{entitlement_of, own_slot, placeholder_of, DpWrapTask, SCHEDULER},
        *,
    };
    use crate::{
        scheduler::{push_preemption_pending, SchedulerType, Task, GLOBAL_WAKE_GET_MUTEX},
        task::{get_task, State},
    };
    use alloc::sync::Arc;
    use awkernel_lib::sync::mutex::MCSNode;
    use core::sync::atomic::AtomicU32;

    /// The task id [`prepare_preemption_on_cpu`] queued as the successor for an
    /// entitlement change (0: none). Only that task gets [`take_rotation`]'s
    /// exception.
    static ROTATION_TASK: [AtomicU32; NUM_MAX_CPU] = array![_ => AtomicU32::new(0); NUM_MAX_CPU];

    /// The DAG a `DpWrap` task belongs to, or `None` for any other scheduler.
    fn dpwrap_dag_of(task: &Task) -> Option<u32> {
        let mut node = MCSNode::new();
        let info = task.info.lock(&mut node);
        match info.scheduler_type {
            SchedulerType::DpWrap(dag_id) => Some(dag_id),
            _ => None,
        }
    }

    /// The `(dag_id, node_id)` of a `DpWrap` task that is a DAG node.
    fn dpwrap_node_of(task: &Task) -> Option<(u32, u32)> {
        let mut node = MCSNode::new();
        let info = task.info.lock(&mut node);
        match info.scheduler_type {
            SchedulerType::DpWrap(dag_id) => info.get_dag_info().map(|d| (dag_id, d.node_id)),
            _ => None,
        }
    }

    /// With [`NODE_SLOTS`]: take `dag_id`'s slot node if it is ready and on
    /// the slot's job. Also returns whether the node was in the ready nodes,
    /// read under the same lock, so the slot record (`perf_timeline`) does not take
    /// the scheduler's lock a second time.
    fn take_slot_node(dag_id: u32, slot: switch_table::NodeSlot) -> (Option<Arc<Task>>, bool) {
        let cpu_id = awkernel_lib::cpu::cpu_id();
        let mut node = MCSNode::new();
        measure::mark(cpu_id, measure::PRE_LOCK);
        let _guard = GLOBAL_WAKE_GET_MUTEX.lock(&mut node);
        measure::mark(cpu_id, measure::WAKE_LOCK);
        let mut node_inner = MCSNode::new();
        let mut data = SCHEDULER.data.lock(&mut node_inner);
        measure::mark(cpu_id, measure::DATA_LOCK);
        let Some(data) = (*data).as_mut() else {
            return (None, false);
        };
        let in_ready = data.ready_nodes.contains_key(&(dag_id, slot.node_id));
        (data.take_node(dag_id, slot), in_ready)
    }

    /// Pop the first runnable task of `dag_id`'s ready queue.
    fn pop_successor(dag_id: u32) -> Option<Arc<Task>> {
        let cpu_id = awkernel_lib::cpu::cpu_id();
        let mut node = MCSNode::new();
        measure::mark(cpu_id, measure::PRE_LOCK);
        let _guard = GLOBAL_WAKE_GET_MUTEX.lock(&mut node);
        measure::mark(cpu_id, measure::WAKE_LOCK);
        let mut node_inner = MCSNode::new();
        let mut data = SCHEDULER.data.lock(&mut node_inner);
        measure::mark(cpu_id, measure::DATA_LOCK);
        let queue = (*data).as_mut()?.queues.get_mut(&dag_id)?;
        loop {
            let DpWrapTask { task, .. } = queue.pop()?;
            crate::task::NUM_DAG_POOL_TASK_IN_QUEUE.fetch_sub(1, Ordering::Relaxed);
            let mut node = MCSNode::new();
            let state = task.info.lock(&mut node).state;
            if !matches!(state, State::Terminated | State::Panicked) {
                return Some(task);
            }
        }
    }

    /// Called at the start of `do_preemption` on `cpu_id` (the IPI 255 path).
    /// Handles a pending [`kick_cpu`], then, if the entitlement moved away from
    /// the running task's DAG, queues the entitled DAG's next task as the
    /// preemption-pending successor.
    pub(crate) fn prepare_preemption_on_cpu(cpu_id: usize) {
        measure::mark(cpu_id, measure::ENTERED);
        if KICK
            .get(cpu_id)
            .is_some_and(|kick| kick.swap(false, Ordering::AcqRel))
        {
            if REPLACE
                .get(cpu_id)
                .is_some_and(|replace| replace.swap(false, Ordering::AcqRel))
            {
                // `cpu_id` is this CPU, so it is always in range.
                let _ = switch_table::jump_cpu_to_latest(cpu_id);
            }
            // Sets the dirty flag itself if the kick brings a switch.
            service_switch_table(cpu_id, Instant::now());
        }

        let dirty = ENTITLEMENT_DIRTY
            .get(cpu_id)
            .is_some_and(|dirty| dirty.swap(false, Ordering::AcqRel));
        if !dirty {
            return;
        }
        let (dag_id, slot) = own_slot();
        let Some(dag_id) = dag_id else {
            if NODE_SLOTS {
                no_dag_successor(cpu_id);
            } else {
                measure::finish(cpu_id, measure::TO_NONE);
            }
            return;
        };
        let Some(current) = get_current_task(cpu_id).and_then(get_task) else {
            // Went idle meanwhile: the run loop picks the DAG up by itself.
            measure::set_path(cpu_id, measure::IDLE);
            return;
        };
        let slot = if NODE_SLOTS { slot } else { None };
        let same = match slot {
            Some(slot) if slot.node_id == switch_table::ANY_NODE => {
                dpwrap_dag_of(&current) == Some(dag_id)
            }
            Some(slot) => dpwrap_node_of(&current) == Some((dag_id, slot.node_id)),
            None => dpwrap_dag_of(&current) == Some(dag_id),
        };
        if let Some(slot) = slot {
            if same {
                super::super::slot_measure::observe(
                    cpu_id,
                    dag_id,
                    slot.node_id,
                    crate::scheduler::dp_wrap::slot_measure::SLOT_RUNNING_HERE,
                    current.id,
                );
            }
        }
        if same {
            measure::finish(cpu_id, measure::SAME);
            return;
        }
        // No ready node of the entitled DAG (or the slot's node is not ready
        // for the slot's job): the running task keeps the CPU until one
        // wakes up (`DpWrapScheduler::wake_task`).
        let successor = match slot {
            Some(slot) => {
                let (taken, _in_ready) = take_slot_node(dag_id, slot);
                #[cfg(feature = "perf_timeline")]
                {
                    let (state, task_id) = match &taken {
                        Some(task) => (super::super::slot_measure::SLOT_READY, task.id),
                        None => super::super::classify_slot(dag_id, slot, _in_ready),
                    };
                    super::super::slot_measure::observe(
                        cpu_id,
                        dag_id,
                        slot.node_id,
                        state,
                        task_id,
                    );
                }
                taken
            }
            .or_else(|| {
                // The slot's node is not ready: stop the running node and
                // leave the slot empty.
                dpwrap_dag_of(&current)?;
                if placeholder_of(cpu_id) == Some(current.id) {
                    return None;
                }
                let placeholder = get_task(placeholder_of(cpu_id)?)?;
                measure::set_path(cpu_id, measure::STOP);
                Some(placeholder)
            }),
            None => pop_successor(dag_id),
        };
        let Some(successor) = successor else {
            measure::finish(cpu_id, measure::NO_SUCCESSOR);
            return;
        };
        measure::decided(cpu_id, successor.id);
        if let Some(rotation) = ROTATION_TASK.get(cpu_id) {
            rotation.store(successor.id, Ordering::Release);
        }
        push_preemption_pending(cpu_id, successor);
    }

    /// With [`NODE_SLOTS`], in a no-DAG slot: an overrun node keeps running;
    /// any other running DAG-Fluid node gives the CPU to the overrun ready
    /// node with the earliest deadline, or is stopped (placeholder) if there
    /// is none.
    fn no_dag_successor(cpu_id: usize) {
        let Some(current) = get_current_task(cpu_id).and_then(get_task) else {
            measure::set_path(cpu_id, measure::IDLE);
            return;
        };
        if dpwrap_dag_of(&current).is_none()
            || placeholder_of(cpu_id) == Some(current.id)
            || super::super::task_overrun(&current)
        {
            measure::finish(cpu_id, measure::TO_NONE);
            return;
        }
        let successor = match super::super::take_overrun_node() {
            Some(task) => Some(task),
            None => {
                measure::set_path(cpu_id, measure::STOP);
                placeholder_of(cpu_id).and_then(get_task)
            }
        };
        let Some(successor) = successor else {
            measure::finish(cpu_id, measure::NO_SUCCESSOR);
            return;
        };
        measure::decided(cpu_id, successor.id);
        if let Some(rotation) = ROTATION_TASK.get(cpu_id) {
            rotation.store(successor.id, Ordering::Release);
        }
        push_preemption_pending(cpu_id, successor);
    }

    /// Called by `do_preemption` before its priority check: true if `next` is
    /// the successor [`prepare_preemption_on_cpu`] queued for an entitlement
    /// change and may therefore preempt `current` regardless of priority.
    pub(crate) fn take_rotation(cpu_id: usize, current: &Task, next: &Task) -> bool {
        let Some(rotation) = ROTATION_TASK.get(cpu_id) else {
            return false;
        };
        if rotation
            .compare_exchange(next.id, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        if NODE_SLOTS {
            // `next` is the slot's node (checked when it was queued), and
            // any other DAG-Fluid node gives way to it, of the same DAG or not.
            return dpwrap_dag_of(current).is_some() && dpwrap_dag_of(next).is_some();
        }
        rotation_allowed(
            entitlement_of(cpu_id),
            dpwrap_dag_of(current),
            dpwrap_dag_of(next),
        )
    }
}

/// Whether `next` may preempt `current` regardless of priority: the CPU is
/// entitled to `next`'s DAG and `current` belongs to another DAG-Fluid DAG.
/// A running task of any other scheduler keeps the normal priority rule.
// Used by `preemption_side::take_rotation`, which `no_preempt` compiles out.
#[cfg_attr(feature = "no_preempt", allow(dead_code))]
fn rotation_allowed(
    entitled: Option<u32>,
    current_dag: Option<u32>,
    next_dag: Option<u32>,
) -> bool {
    match (entitled, current_dag, next_dag) {
        (Some(entitled), Some(current), Some(next)) => next == entitled && current != entitled,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{super::entitlement_of, *};

    #[test]
    fn same_dag_or_nothing_new_needs_no_switch() {
        assert_eq!(switch_action(Some(1), Some(1), true), SwitchAction::Nothing);
        assert_eq!(
            switch_action::<u32>(None, None, true),
            SwitchAction::Nothing
        );
        // Losing the entitlement with nothing to switch to.
        assert_eq!(switch_action(Some(1), None, true), SwitchAction::Nothing);
        assert_eq!(switch_action(Some(1), None, false), SwitchAction::Nothing);
    }

    #[test]
    fn new_dag_preempts_only_a_running_cpu() {
        assert_eq!(switch_action(Some(1), Some(2), true), SwitchAction::Preempt);
        assert_eq!(switch_action(None, Some(2), true), SwitchAction::Preempt);
        assert_eq!(
            switch_action(Some(1), Some(2), false),
            SwitchAction::PickUpWhenIdle
        );
        assert_eq!(
            switch_action(None, Some(2), false),
            SwitchAction::PickUpWhenIdle
        );
    }

    #[test]
    fn another_node_of_the_same_dag_is_a_switch() {
        use switch_table::NodeSlot;
        let a = Some((1, Some(NodeSlot { node_id: 2, job: 0 })));
        let b = Some((1, Some(NodeSlot { node_id: 3, job: 0 })));
        let a_next_job = Some((1, Some(NodeSlot { node_id: 2, job: 1 })));
        assert_eq!(switch_action(a, b, true), SwitchAction::Preempt);
        assert_eq!(switch_action(a, a_next_job, true), SwitchAction::Preempt);
        assert_eq!(switch_action(a, a, true), SwitchAction::Nothing);
        assert_eq!(switch_action(a, None, true), SwitchAction::Nothing);
    }

    #[test]
    fn rotation_only_from_another_dag_to_the_entitled_one() {
        // Old DAG 1 -> entitled DAG 2.
        assert!(rotation_allowed(Some(2), Some(1), Some(2)));
        // The successor is not of the entitled DAG.
        assert!(!rotation_allowed(Some(2), Some(1), Some(3)));
        // The running task already belongs to the entitled DAG.
        assert!(!rotation_allowed(Some(2), Some(2), Some(2)));
        // The running task is not a DpWrap task: normal priority rule.
        assert!(!rotation_allowed(Some(2), None, Some(2)));
        // No entitlement at all.
        assert!(!rotation_allowed(None, Some(1), Some(2)));
        // The successor is not a DpWrap task.
        assert!(!rotation_allowed(Some(2), Some(1), None));
    }

    #[test]
    fn apply_due_marks_dirty_only_for_a_running_cpu() {
        // CPU ids far from the ones other tests could touch; no task runs
        // on them in unit tests, so this exercises the idle side.
        let cpu = NUM_MAX_CPU - 1;
        assert_eq!(
            apply_due(cpu, Some(7), None),
            (None, SwitchAction::PickUpWhenIdle)
        );
        assert_eq!(entitlement_of(cpu), Some(7));
        assert!(!ENTITLEMENT_DIRTY[cpu].load(Ordering::Acquire));
        assert_eq!(apply_due(cpu, None, None), (Some(7), SwitchAction::Nothing));
        assert_eq!(entitlement_of(cpu), None);
        assert_eq!(
            apply_due(NUM_MAX_CPU, Some(1), None),
            (None, SwitchAction::Nothing),
            "out-of-range CPU is ignored"
        );
    }
}
