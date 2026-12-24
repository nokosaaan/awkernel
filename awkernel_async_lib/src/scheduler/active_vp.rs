//! V-Fed's active-VP scheduler ([`crate::dag_sched::policy::vfed`]): the
//! highest-priority tier, one exclusive slot per core in a heavy DAG's
//! active-VP group. Reuses [`super::edf`]'s cpu_set-restricted
//! affinity queue and preemption requests (`vp_queue`) for the actual
//! dispatch/migration/preemption mechanics (an active-VP group behaves
//! exactly like a `EDF` cluster there — greedy, work-conserving,
//! preemption and migration freely allowed among the group's own cores),
//! and adds two things `EDF` does not need:
//!
//! - A strict preference for the group's *leading* core (the paper's rule:
//!   a non-leading core may only take active-VP work while the leading
//!   core is busy). Enforced entirely on the *pop* side, in
//!   [`ActiveVpScheduler::get_next`] — not by restricting which cpu_set an
//!   entry is *pushed* with, which cannot correctly express "leading may
//!   still be idle when a second vertex becomes eligible while leading is
//!   already serving a first one". Both a task's own `wake_task` and every
//!   core's `get_next` hold `GLOBAL_WAKE_GET_MUTEX`, so `get_next`'s check
//!   of "is my group's leading core currently running something" is
//!   race-free.
//! - A replenishable per-job execution budget per core that forces the
//!   served task off a core once exhausted (see [`tick_budget`]), freeing
//!   that core for a complementary passive-VP (`super::passive_vp`, not
//!   yet implemented — see that module's doc for why this scheduler alone
//!   does not yet complete V-Fed's mechanism).
//!
//! # WCET contract (tick path: [`tick_budget`], [`mark_idle`])
//! - No heap allocation.
//! - No blocking, no `.await`.
//! - Bounded: O(1) per call (fixed-size per-cpu array access only).
//! - Never panics for any `cpu_id < NUM_MAX_CPU` (the only caller,
//!   [`crate::scheduler::wake_task`]'s per-cpu loop, already bounds it that
//!   way); out-of-range ids are rejected via `.get()`, not indexed.
//! - Does not log, format, or call user code.

use super::{
    get_priority, perf_wake,
    vp_queue::{self, VpQueue},
    ClusteredKey, ConditionalNext, Scheduler, SchedulerType, Task,
};
use crate::atomic_u64::AtomicU64;
use crate::{
    dag::{calculate_and_update_dag_deadline, is_job_release_wake},
    task::{get_task_running, PriorityValue, MAX_TASK_PRIORITY},
};
use alloc::sync::Arc;
use array_macro::array;
use awkernel_lib::{
    cpu::{masked_workers, num_cpu, CpuSet, NUM_MAX_CPU},
    sync::mutex::{MCSNode, Mutex},
};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Sentinel `LEADING_OF` value meaning "this core is not currently part of
/// any active-VP group." Not a valid cpu id (bounded well below
/// `NUM_MAX_CPU`), so it can never be confused with a real leading cpu.
const NO_GROUP: usize = usize::MAX;

/// For each core currently part of an active-VP group, the leading core of
/// *that* group (a core maps to itself if it *is* the leading one).
/// `NO_GROUP` if `cpu` is not currently part of any active-VP group. Kept
/// up to date from [`ActiveVpScheduler::wake_task`] (derived from the
/// waking task's own `SchedulerType::ActiveVp`, so it never drifts from
/// what admission decided) rather than a separate admission-time setter,
/// so this module has a single place that writes it.
static LEADING_OF: [AtomicUsize; NUM_MAX_CPU] =
    array![_ => AtomicUsize::new(NO_GROUP); NUM_MAX_CPU];

/// The leading core of `cpu`'s active-VP group, or `None` if `cpu` is not
/// currently part of one.
fn leading_of(cpu: usize) -> Option<usize> {
    match LEADING_OF.get(cpu) {
        Some(leading) => match leading.load(Ordering::Relaxed) {
            NO_GROUP => None,
            leading => Some(leading),
        },
        None => None,
    }
}

/// Record `cpu`'s group's leading core. Called from this module's own
/// `wake_task` (the whole `cpu_set`) and from
/// [`super::mixed_vp::MixedVpScheduler::wake_task`] (only the mixed task's
/// own `active_set` — never its borrowed `passive_set`, which belongs to a
/// *different* DAG's active-VP group and must keep whatever leading core
/// *that* DAG already recorded here).
pub(crate) fn set_leading(cpu: usize, leading_cpu: usize) {
    if let Some(slot) = LEADING_OF.get(cpu) {
        slot.store(leading_cpu, Ordering::Relaxed);
    }
}

/// Whether `cpu` may take active-VP work *right now*: budget remaining, and
/// — if `cpu` is a non-leading member of a group whose leading core is
/// currently idle — deferring to the paper's leading-preference rule (see
/// the module doc). Shared by [`ActiveVpScheduler::get_next`] and
/// [`super::mixed_vp::MixedVpScheduler::get_next`]'s own-active-core branch:
/// a mixed group's active portion is budget/leading-gated exactly like a
/// pure active-VP group's, since [`set_initial_budget`] and [`set_leading`]
/// are called identically for both (`dag_sched::policy::vfed` never
/// distinguishes pure vs. mixed when arming a claimed active core).
pub(crate) fn active_eligible(cpu_id: usize) -> bool {
    if !has_budget(cpu_id) {
        return false;
    }
    if let Some(leading) = leading_of(cpu_id) {
        if leading != cpu_id && get_task_running(leading).task_id == 0 {
            return false;
        }
    }
    true
}

/// Each active-VP core's initial (replenish-to) budget, in microseconds (the
/// unit of `awkernel_lib::delay::uptime()`, which [`tick_budget`] charges it
/// with). `0` means "no active-VP group currently claims this core." Set once
/// by [`set_initial_budget`] when a heavy DAG's active-VP group is armed
/// (`dag_sched::policy::vfed::VFedAssignment::arm_budgets`)
/// (mirrors `task::NUM_CLUSTERED_TASKS_ALIVE`: per-cpu metadata fixed at
/// admission/spawn time, read continuously by the scheduler).
static INITIAL_BUDGET: [AtomicU64; NUM_MAX_CPU] = array![_ => AtomicU64::new(0); NUM_MAX_CPU];

/// Each active-VP core's remaining budget for the *current* job. Replenished
/// to `INITIAL_BUDGET[cpu]` at job release (see [`replenish`]), decremented
/// as the served task executes there (see [`tick_budget`]). `0` blocks
/// further dispatch onto this core until the next replenishment (see
/// [`ActiveVpScheduler::get_next`]).
static BUDGET_REMAINING: [AtomicU64; NUM_MAX_CPU] = array![_ => AtomicU64::new(0); NUM_MAX_CPU];

/// Nanosecond timestamp `tick_budget` last measured elapsed time from, per
/// core. Distinct from a task's own `last_executed_time` (task.rs): that
/// resets on every redispatch, so it cannot by itself accumulate a job's
/// *total* consumption across a preemption-then-resume; this instead
/// tracks per-tick deltas, reset only on an idle-to-running transition (see
/// [`WAS_RUNNING`]) so an idle gap is never charged against the budget.
static LAST_TICK: [AtomicU64; NUM_MAX_CPU] = array![_ => AtomicU64::new(0); NUM_MAX_CPU];

/// Whether `cpu`'s active-VP was known to be running as of the last tick.
static WAS_RUNNING: [AtomicBool; NUM_MAX_CPU] = array![_ => AtomicBool::new(false); NUM_MAX_CPU];

/// Claim `cpu` for an active-VP group with initial (per-job) budget
/// `budget_us` (microseconds), and arm its remaining budget so it is immediately usable
/// (equivalent to the group's first job having just been released). Called
/// once per core by `dag_sched::policy::vfed::VFedAssignment::arm_budgets` for a heavy DAG's
/// active-VP group.
#[cfg(feature = "sched_edf")] // Only V-Fed sets budgets.
pub(crate) fn set_initial_budget(cpu: usize, budget_us: u64) {
    let Some(initial) = INITIAL_BUDGET.get(cpu) else {
        return;
    };
    initial.store(budget_us, Ordering::Relaxed);
    if let Some(remaining) = BUDGET_REMAINING.get(cpu) {
        remaining.store(budget_us, Ordering::Relaxed);
    }
}

/// Release `cpu` from active-VP duty (its DAG was torn down), so a later
/// admission can reuse it without inheriting a stale budget.
///
/// No caller yet: nothing in this codebase tears a DAG down once admitted
/// (the same gap `dag_sched::resource::release_cluster` documents for
/// Federated's cluster release). Kept ready for when that exists, rather
/// than added later as an afterthought once budgets can already go stale.
#[allow(dead_code)]
pub(crate) fn release_budget(cpu: usize) {
    if let Some(initial) = INITIAL_BUDGET.get(cpu) {
        initial.store(0, Ordering::Relaxed);
    }
    if let Some(remaining) = BUDGET_REMAINING.get(cpu) {
        remaining.store(0, Ordering::Relaxed);
    }
    if let Some(leading) = LEADING_OF.get(cpu) {
        leading.store(NO_GROUP, Ordering::Relaxed);
    }
}

/// Replenish every core in `cpu_set` to its `INITIAL_BUDGET`. Called at job
/// release (see [`is_job_release_wake`]).
pub(crate) fn replenish(cpu_set: CpuSet) {
    for cpu in cpu_set.iter() {
        if let (Some(initial), Some(remaining)) =
            (INITIAL_BUDGET.get(cpu), BUDGET_REMAINING.get(cpu))
        {
            remaining.store(initial.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }
}

/// True if `cpu` currently has active-VP budget remaining (i.e. is not
/// exhausted for the current job). Also true for a core with no active-VP
/// at all (`INITIAL_BUDGET[cpu] == 0`), since "no active-VP here" must not
/// block anything — only genuine exhaustion (armed but spent) should.
fn has_budget(cpu: usize) -> bool {
    let Some(remaining) = BUDGET_REMAINING.get(cpu) else {
        return false;
    };
    let Some(initial) = INITIAL_BUDGET.get(cpu) else {
        return false;
    };
    initial.load(Ordering::Relaxed) == 0 || remaining.load(Ordering::Relaxed) > 0
}

/// Called once per tick (see the module's WCET contract) for `cpu_id` when
/// its currently-running task is *not* an active-VP task: resets the
/// idle-to-running edge detector so the next time an active-VP task runs
/// there, the gap while idle is not charged against its budget.
pub(crate) fn mark_idle(cpu_id: usize) {
    if let Some(was_running) = WAS_RUNNING.get(cpu_id) {
        was_running.store(false, Ordering::Relaxed);
    }
}

/// Called once per tick for `cpu_id` while an active-VP task is currently
/// running there: charge the elapsed time since the last tick against
/// `cpu_id`'s remaining budget. See the module's WCET contract.
///
/// Deliberately does **not** force an IPI-driven preemption when the
/// budget reaches 0 here — see the "soft cap" note below. Enforcement is
/// instead "soft": [`ActiveVpScheduler::get_next`] already refuses to
/// dispatch anything new onto a budget-exhausted core (`has_budget`), and
/// a task's own next cooperative yield point (an `.await` inside its
/// future, which every well-behaved task must have anyway to be
/// schedulable at all) is when it actually loses the core. A task
/// mid-poll when its budget expires can therefore run somewhat past
/// `θz` — bounded by its own poll-to-poll granularity, not by this
/// function — which is a real gap from the paper's exact-budget model,
/// tracked as follow-up work once a safer forced-preemption path exists.
///
/// # Why not force it here
/// An earlier version called `awkernel_lib::interrupt::send_ipi` (mirroring
/// `PrioritizedRR::invoke_preemption_tick`) to preempt the running task the
/// moment its budget hit 0. Under QEMU this reproducibly **hung** two
/// active-VP tasks sharing one group: the IPI's handler
/// (`task::preempt::do_preemption`) only performs a real context-switch
/// when there was a *specific* successor task to hand the core to (the
/// "a higher-priority arrival displaces a victim" use case) — but budget
/// expiry has no such successor in mind, only "stop now". Pushing
/// whatever `get_next_task(false)` happened to find (often the sibling
/// active-VP task itself) meant the displaced task was parked in
/// `task::preempt::PREEMPTED_TASKS[cpu_id]`, which is only drained by
/// `re_schedule()` on that *same* cpu's *next* preemption-driven context
/// switch — not guaranteed to ever happen, so the parked task could go
/// unwoken forever. Reproduced with `applications/tests/test_active_vp`
/// (two tasks, budgets small enough to exhaust within the test): both
/// tasks stopped mid-run and never resumed. Fixed by removing the forced
/// preemption rather than by chasing the exact successor-task semantics
/// `do_preemption` needs, given the risk of a missed-wakeup hang in RT
/// scheduler code outweighs the precision lost by a soft cap.
pub(crate) fn tick_budget(cpu_id: usize) {
    let (Some(last_tick), Some(was_running), Some(remaining)) = (
        LAST_TICK.get(cpu_id),
        WAS_RUNNING.get(cpu_id),
        BUDGET_REMAINING.get(cpu_id),
    ) else {
        return;
    };

    let now = awkernel_lib::delay::uptime();

    if !was_running.swap(true, Ordering::Relaxed) {
        // Just started running (again) after being idle or serving a
        // different scheduler class; don't charge the gap.
        last_tick.store(now, Ordering::Relaxed);
        return;
    }

    let previous = last_tick.swap(now, Ordering::Relaxed);
    let elapsed = now.saturating_sub(previous);
    let before = remaining.load(Ordering::Relaxed);
    remaining.store(before.saturating_sub(elapsed), Ordering::Relaxed);
}

pub struct ActiveVpScheduler {
    data: Mutex<Option<VpQueue>>,
    priority: u8,
}

impl Scheduler for ActiveVpScheduler {
    fn wake_task(&self, task: Arc<Task>) {
        let (wake_time, absolute_deadline, node_priority, cpu_set, leading_cpu, released) = {
            let mut node_inner = MCSNode::new();
            let mut info = task.info.lock(&mut node_inner);
            let dag_info = info.get_dag_info();
            match info.scheduler_type {
                SchedulerType::ActiveVp(cpu_set, leading_cpu) => {
                    let wake_time = awkernel_lib::delay::uptime();
                    perf_wake::begin();
                    let (absolute_deadline, node_priority) = if let Some(ref dag_info) = dag_info {
                        if is_job_release_wake(dag_info, info.state) {
                            replenish(cpu_set);
                        }
                        (
                            calculate_and_update_dag_deadline(dag_info, wake_time, info.state),
                            crate::dag::get_node_priority(dag_info.dag_id, dag_info.node_id),
                        )
                    } else {
                        (wake_time, 0)
                    };
                    let released = perf_wake::take();

                    // `PriorityInfo` cannot hold a later deadline.
                    let absolute_deadline = absolute_deadline.min(MAX_TASK_PRIORITY);

                    task.priority
                        .update_priority_info(self.priority, MAX_TASK_PRIORITY - absolute_deadline);
                    info.update_absolute_deadline(absolute_deadline);

                    (
                        wake_time,
                        absolute_deadline,
                        node_priority,
                        cpu_set,
                        leading_cpu,
                        released,
                    )
                }
                _ => unreachable!(),
            }
        };

        if cpu_set.is_empty() || masked_workers(cpu_set, num_cpu()) != cpu_set {
            unreachable!("ActiveVp: cpu_set {cpu_set:?} was not normalized by spawn");
        }

        // Keep `LEADING_OF` current for every core in this group — cheap
        // (bounded by the group's size, a handful of cores) and derived
        // straight from this task's own `SchedulerType`, so it can never
        // drift from what admission decided.
        for cpu in cpu_set.iter() {
            set_leading(cpu, leading_cpu);
        }

        // No leading-vs-non-leading distinction here: both are equally
        // valid *push* targets (the preference is enforced at *pop* time
        // instead, see `get_next`, because only that side can race-freely
        // observe "is leading busy right now", per the
        // `GLOBAL_WAKE_GET_MUTEX` that `enqueue` and `get_next` share).
        vp_queue::enqueue(
            &self.data,
            &task,
            (absolute_deadline, u64::MAX - node_priority, wake_time),
            cpu_set,
            released,
        );
    }

    fn get_next(&self) -> Option<Arc<Task>> {
        let cpu_id = awkernel_lib::cpu::cpu_id();

        // Budget, and (for a non-leading core) the leading-preference rule
        // (paper's rule — see the module doc); race-free because
        // `wake_task` (the only other place `RUNNING`/this scheduler's
        // queue state changes) holds the same `GLOBAL_WAKE_GET_MUTEX`
        // `get_next_task` already does.
        if !active_eligible(cpu_id) {
            return None;
        }

        match vp_queue::take_head_if(&self.data, self.priority, &|_| true) {
            ConditionalNext::Taken(task) => Some(task),
            ConditionalNext::Empty | ConditionalNext::Rejected => None,
        }
    }

    fn get_next_if(&self, pred: &dyn Fn(PriorityValue) -> bool) -> ConditionalNext {
        // The same rule as in `get_next`. A task that this CPU must not take
        // stays in the run queue, so other schedulers are examined.
        if !active_eligible(awkernel_lib::cpu::cpu_id()) {
            return ConditionalNext::Empty;
        }
        vp_queue::take_head_if(&self.data, self.priority, pred)
    }

    fn get_claimed_if(
        &self,
        key: &ClusteredKey,
        pred: &dyn Fn(PriorityValue) -> bool,
    ) -> ConditionalNext {
        // See `vp_queue::is_preempting`.
        if !vp_queue::is_preempting() && !active_eligible(awkernel_lib::cpu::cpu_id()) {
            return ConditionalNext::Empty;
        }
        vp_queue::take_claimed_if(&self.data, self.priority, key, pred)
    }

    fn leaves_task_to_idle_cpu(&self) -> bool {
        true
    }

    fn scheduler_name(&self) -> SchedulerType {
        SchedulerType::ActiveVp(CpuSet::empty(), 0)
    }

    fn priority(&self) -> u8 {
        self.priority
    }

    fn queued_cpu_mask(&self) -> CpuSet {
        let mut node = MCSNode::new();
        let data = self.data.lock(&mut node);
        match &*data {
            Some(queue) => queue.affinity_mask(),
            None => CpuSet::empty(),
        }
    }
}

pub static SCHEDULER: ActiveVpScheduler = ActiveVpScheduler {
    data: Mutex::new(None),
    priority: get_priority(&SchedulerType::ActiveVp(CpuSet::empty(), 0)),
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_set_and_replenish_budget() {
        set_initial_budget(200, 5_000);
        assert!(has_budget(200));

        // Drain it directly to simulate consumption, then confirm
        // replenish restores it.
        BUDGET_REMAINING[200].store(0, Ordering::Relaxed);
        assert!(!has_budget(200));

        replenish(CpuSet::empty().with(200));
        assert!(has_budget(200));

        release_budget(200);
        assert!(has_budget(200)); // "no active-VP here" reads as available
    }

    #[test]
    fn test_has_budget_true_when_no_active_vp_claimed() {
        // A core never claimed by `set_initial_budget` (INITIAL_BUDGET == 0)
        // must never block dispatch — only genuine exhaustion should.
        assert!(has_budget(201));
    }

    #[test]
    fn test_tick_budget_does_not_charge_idle_gap() {
        set_initial_budget(202, 1_000_000); // 1 s in microseconds, plenty of headroom
        mark_idle(202);
        // First tick after being idle: primes LAST_TICK, charges nothing.
        tick_budget(202);
        let after_first = BUDGET_REMAINING[202].load(Ordering::Relaxed);
        assert_eq!(after_first, 1_000_000);
    }

    #[test]
    fn test_leading_of_defaults_to_no_group() {
        // A core never assigned to any active-VP group.
        assert_eq!(leading_of(210), None);
    }

    #[test]
    fn test_leading_of_reflects_group_membership() {
        LEADING_OF[211].store(211, Ordering::Relaxed); // leading maps to itself
        LEADING_OF[212].store(211, Ordering::Relaxed); // non-leading maps to leading
        assert_eq!(leading_of(211), Some(211));
        assert_eq!(leading_of(212), Some(211));

        release_budget(211);
        assert_eq!(leading_of(211), None);
    }
}
