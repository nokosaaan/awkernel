//! V-Fed's passive-VP scheduler ([`crate::dag_sched::policy::vfed`]): the
//! complementary, low-priority half of [`super::active_vp`] — a task
//! assigned to one or more *other* DAGs' leftover active-VP capacity
//! (Theorem 2/4's passive-VPs).
//!
//! Structurally almost identical to [`super::edf`] (same
//! cpu_set-restricted affinity queue, same preemption requests,
//! copied rather than shared because it is a separate, independently
//! reasoned-about priority tier — see `crate::scheduler::SchedulerType`'s
//! doc on `PRIORITY_LIST` ordering). The one addition: [`get_next`] yields
//! (returns `None` without even touching the queue) whenever the cpu's
//! active-VP owner is currently executing there. This is the exact
//! "unavailable if the active-VP on that processor is executing" rule the
//! papers' passive-VP definition uses; it is checked, not assumed, by
//! reading `task::RUNNING` (via `get_task_running`) and the running task's
//! own `SchedulerType` — both already-authoritative, always-current state
//! the executor itself maintains, so this adds no new bookkeeping and
//! cannot drift out of sync with it.
//!
//! A passive-VP task can never need to preempt the active-VP owner: since
//! `PriorityInfo` packs `(scheduler_class_priority, task_priority)` and
//! `ActiveVp` sits above `PassiveVp` in `PRIORITY_LIST`, the generic
//! priority comparison of `scheduler::request_preemption` is *never* true when `target_task` is the
//! active-VP owner — no special case needed, the packed comparison already
//! rules it out.
//!
//! # WCET contract ([`active_vp_is_busy`])
//! - No heap allocation, no blocking, no `.await`.
//! - O(1): one atomic load (`get_task_running`) plus one bounded lookup
//!   (`get_scheduler_type_by_task_id`, itself a `BTreeMap` lookup bounded
//!   by the live task count) and one info-lock acquisition — the same cost
//!   `scheduler::request_preemption` already pays per
//!   candidate cpu, not a new class of expense.
//! - Never panics.

use super::{
    get_priority, perf_wake,
    vp_queue::{self, VpQueue},
    ClusteredKey, ConditionalNext, Scheduler, SchedulerType, Task,
};
use crate::{
    dag::calculate_and_update_dag_deadline,
    task::{get_scheduler_type_by_task_id, get_task_running, PriorityValue, MAX_TASK_PRIORITY},
};
use alloc::sync::Arc;
use awkernel_lib::{
    cpu::{masked_workers, num_cpu, CpuSet},
    sync::mutex::{MCSNode, Mutex},
};

/// True if `cpu`'s active-VP owner is currently executing something there
/// right now — the exact condition the papers key passive-VP
/// availability on. `false` (available to passive-VP work) both when the
/// cpu is genuinely idle and when whatever is running there is not an
/// active-VP task at all (e.g. this same passive-VP task already running).
///
/// A pure [`SchedulerType::ActiveVp`] task running on `cpu_id` is always
/// its own group's owner. A [`SchedulerType::MixedVp`] task counts too, but
/// *only* while `cpu_id` is one of its own `active_set` cores — the same
/// task could equally be running on `cpu_id` as a *borrower* of some other
/// DAG's passive-VP (its own `passive_set`), which must not read as "the
/// owner is busy" here (that would be asking whether `cpu_id`'s owner is
/// busy running some *other* DAG's borrowed execution, a category error).
/// Shared by [`PassiveVpScheduler::get_next`] and
/// [`super::mixed_vp::MixedVpScheduler::get_next`]'s own borrowed-core
/// branch.
pub(crate) fn active_vp_is_busy(cpu_id: usize) -> bool {
    let running = get_task_running(cpu_id);
    if running.task_id == 0 {
        return false;
    }
    match get_scheduler_type_by_task_id(running.task_id) {
        Some(SchedulerType::ActiveVp(_, _)) => true,
        Some(SchedulerType::MixedVp(active_set, _, _)) => active_set.contains(cpu_id),
        _ => false,
    }
}

pub struct PassiveVpScheduler {
    data: Mutex<Option<VpQueue>>,
    priority: u8,
}

impl Scheduler for PassiveVpScheduler {
    fn wake_task(&self, task: Arc<Task>) {
        let (wake_time, absolute_deadline, node_priority, cpu_set, released) = {
            let mut node_inner = MCSNode::new();
            let mut info = task.info.lock(&mut node_inner);
            let dag_info = info.get_dag_info();
            match info.scheduler_type {
                SchedulerType::PassiveVp(cpu_set) => {
                    let wake_time = awkernel_lib::delay::uptime();
                    perf_wake::begin();
                    let (absolute_deadline, node_priority) = if let Some(ref dag_info) = dag_info {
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
                        released,
                    )
                }
                _ => unreachable!(),
            }
        };

        if cpu_set.is_empty() || masked_workers(cpu_set, num_cpu()) != cpu_set {
            unreachable!("PassiveVp: cpu_set {cpu_set:?} was not normalized by spawn");
        }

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
        if active_vp_is_busy(cpu_id) {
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
        if active_vp_is_busy(awkernel_lib::cpu::cpu_id()) {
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
        if !vp_queue::is_preempting() && active_vp_is_busy(awkernel_lib::cpu::cpu_id()) {
            return ConditionalNext::Empty;
        }
        vp_queue::take_claimed_if(&self.data, self.priority, key, pred)
    }

    fn leaves_task_to_idle_cpu(&self) -> bool {
        true
    }

    fn scheduler_name(&self) -> SchedulerType {
        SchedulerType::PassiveVp(CpuSet::empty())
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

pub static SCHEDULER: PassiveVpScheduler = PassiveVpScheduler {
    data: Mutex::new(None),
    priority: get_priority(&SchedulerType::PassiveVp(CpuSet::empty())),
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_active_vp_is_busy_false_when_idle() {
        // cpu 0 is never assigned a running task in this test process.
        assert!(!active_vp_is_busy(0));
    }
}
