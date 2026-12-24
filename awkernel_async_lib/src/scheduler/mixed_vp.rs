//! V-Fed's mixed active+passive scheduler ([`crate::dag_sched::policy::vfed`],
//! Theorem 4): a heavy DAG whose active-VP group came up short on free
//! cores, topped up with *other* DAGs' leftover passive-VPs. A single task
//! registered with [`crate::scheduler::SchedulerType::MixedVp`] must
//! therefore be dispatchable on **both** its own budget/leading-gated
//! `active_set` cores (exactly [`super::active_vp`]'s rules) **and** its
//! borrowed `passive_set` cores (exactly [`super::passive_vp`]'s rule:
//! available only while that core's own active-VP owner isn't executing
//! there) — whichever becomes eligible first, work-conserving across both.
//!
//! # Why one queue, not two
//!
//! A DAG's ready nodes are individually spawned tasks; at any moment there
//! may be more of them ready than this group's `active_set` alone can run,
//! which is exactly when the `passive_set` top-up matters. A given node
//! must be claimable from *either* set but **only once** — pushing the same
//! wake into two separate scheduler queues (one restricted to `active_set`,
//! one to `passive_set`) would let two different cpus both pop it (nothing
//! links the two entries together). Instead this module pushes **one**
//! queue entry per wake, with `affinity = active_set ∪ passive_set`:
//! [`affinity_btree_queue::AffinityBTreeQueue`] already guarantees an entry
//! is popped by at most one cpu among its affinity set — the same primitive
//! `EDF`'s own multi-core clusters already rely on — so no new
//! claim/invalidate bookkeeping is needed for that part.
//!
//! What *is* new: which gate applies depends on which side of the union
//! `cpu_id` falls on for the *specific* entry being considered, and that is
//! only knowable once it's popped (querying the popped task's own
//! `SchedulerType::MixedVp`). [`MixedVpScheduler::get_next`] therefore pops
//! candidates in priority order, defers (holds aside, not discarded) any
//! whose applicable gate isn't satisfied yet, and re-pushes every deferred
//! entry before returning — so a higher-priority but momentarily-ineligible
//! entry (e.g. this group's own vertex with its active-side budget
//! currently exhausted) can never block a lower-priority but
//! currently-eligible one (e.g. a different vertex eligible on a borrowed
//! core) from being found. Bounded by the number of currently-queued
//! entries actually reachable from `cpu_id`, the same bound the
//! Terminated/Panicked-skipping loop every clustered scheduler already has.
//!
//! # WCET
//! No longer O(1) like the pure schedulers' pop path (the defer/re-push
//! loop can visit more than one entry), but bounded by the live queue depth
//! for `cpu_id` — the same class of bound already accepted for the
//! terminated/panicked-skipping loop shared by every clustered scheduler in
//! this codebase.

use super::{
    active_vp, get_priority, passive_vp, perf_wake,
    vp_queue::{self, VpQueue},
    ClusteredKey, ClusteredTask, ConditionalNext, Scheduler, SchedulerType, Task,
};
use crate::{
    dag::{calculate_and_update_dag_deadline, is_job_release_wake},
    task::{PriorityValue, MAX_TASK_PRIORITY},
};
use alloc::{sync::Arc, vec::Vec};
use awkernel_lib::{
    cpu::{masked_workers, num_cpu, CpuSet},
    sync::mutex::{MCSNode, Mutex},
};

/// A popped queue entry held aside by `get_next`: `(key, cpu_set, task)`.
type DeferredEntry = ((u64, u64, u64), CpuSet, ClusteredTask<Arc<Task>>);

pub struct MixedVpScheduler {
    data: Mutex<Option<VpQueue>>,
    priority: u8,
}

/// Whether `cpu_id` may take `task` now: by the active-VP rule on a core of
/// the task's own `active_set`, by the passive-VP rule on a borrowed one.
fn may_take(task: &Task, cpu_id: usize) -> bool {
    let active_set = {
        let mut node = MCSNode::new();
        let info = task.info.lock(&mut node);
        match info.scheduler_type {
            SchedulerType::MixedVp(active_set, _, _) => active_set,
            // The task has panicked: `start` or its next wake handles it.
            _ => return true,
        }
    };
    if active_set.contains(cpu_id) {
        active_vp::active_eligible(cpu_id)
    } else {
        !passive_vp::active_vp_is_busy(cpu_id)
    }
}

impl Scheduler for MixedVpScheduler {
    fn wake_task(&self, task: Arc<Task>) {
        let (
            wake_time,
            absolute_deadline,
            node_priority,
            active_set,
            leading_cpu,
            cpu_set,
            released,
        ) = {
            let mut node_inner = MCSNode::new();
            let mut info = task.info.lock(&mut node_inner);
            let dag_info = info.get_dag_info();
            match info.scheduler_type {
                SchedulerType::MixedVp(active_set, leading_cpu, passive_set) => {
                    let wake_time = awkernel_lib::delay::uptime();
                    perf_wake::begin();
                    let (absolute_deadline, node_priority) = if let Some(ref dag_info) = dag_info {
                        if is_job_release_wake(dag_info, info.state) {
                            // Only this group's own cores replenish here —
                            // the borrowed `passive_set` cores' budgets (if
                            // any) belong to whichever *other* DAG owns
                            // them, replenished by that DAG's own wake.
                            active_vp::replenish(active_set);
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

                    let cpu_set = active_set.union(passive_set);
                    (
                        wake_time,
                        absolute_deadline,
                        node_priority,
                        active_set,
                        leading_cpu,
                        cpu_set,
                        released,
                    )
                }
                _ => unreachable!(),
            }
        };

        if cpu_set.is_empty() || masked_workers(cpu_set, num_cpu()) != cpu_set {
            unreachable!("MixedVp: cpu_set {cpu_set:?} was not normalized by spawn");
        }

        // Only this group's own active cores get a leading-core record here
        // — a borrowed passive core's leading core belongs to a *different*
        // DAG's active-VP group and must be left exactly as that DAG's own
        // `wake_task` set it.
        for cpu in active_set.iter() {
            active_vp::set_leading(cpu, leading_cpu);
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
        match self.get_next_if(&|_| true) {
            ConditionalNext::Taken(task) => Some(task),
            ConditionalNext::Empty | ConditionalNext::Rejected => None,
        }
    }

    fn get_next_if(&self, pred: &dyn Fn(PriorityValue) -> bool) -> ConditionalNext {
        let cpu_id = awkernel_lib::cpu::cpu_id();

        let mut node = MCSNode::new();
        let mut data = self.data.lock(&mut node);
        let Some(queue) = (*data).as_mut() else {
            return ConditionalNext::Empty;
        };

        // Entries popped but not eligible for `cpu_id` *specifically* right
        // now (see the module doc) — held aside and re-pushed unchanged
        // before this call returns, so they remain available to whichever
        // cpu (possibly this same one, next time) they're actually eligible
        // for.
        let mut deferred: Vec<DeferredEntry> = Vec::new();

        let next = loop {
            let Some(key) = queue.peek_key_for_cpu(cpu_id) else {
                break ConditionalNext::Empty;
            };
            if !pred(vp_queue::key_priority(self.priority, &key)) {
                break ConditionalNext::Rejected;
            }
            let Some((_, entry_cpu_set, mut entry)) = queue.remove(&key) else {
                break ConditionalNext::Empty;
            };
            let Some(task) = entry.take() else {
                continue;
            };

            let entry = ClusteredTask::new(task.clone());
            if !may_take(&task, cpu_id) {
                deferred.push((key.priority, entry_cpu_set, entry));
                continue;
            }
            if let Some(task) = vp_queue::start(entry) {
                break ConditionalNext::Taken(task);
            }
        };

        for (priority, entry_cpu_set, entry) in deferred {
            let _ = queue.push(priority, entry_cpu_set, entry);
        }

        next
    }

    /// An entry that `get_next_if` deferred has got another key, so its claim
    /// is not found here. `get_next_if` finds it instead, if this CPU may
    /// take it.
    fn get_claimed_if(
        &self,
        key: &ClusteredKey,
        pred: &dyn Fn(PriorityValue) -> bool,
    ) -> ConditionalNext {
        // The rule depends on the task, which the key does not tell. An idle
        // CPU therefore examines the queue in `get_next` (see
        // `vp_queue::is_preempting`).
        if !vp_queue::is_preempting() {
            return ConditionalNext::Empty;
        }
        vp_queue::take_claimed_if(&self.data, self.priority, key, pred)
    }

    fn leaves_task_to_idle_cpu(&self) -> bool {
        true
    }

    fn scheduler_name(&self) -> SchedulerType {
        SchedulerType::MixedVp(CpuSet::empty(), 0, CpuSet::empty())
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

pub static SCHEDULER: MixedVpScheduler = MixedVpScheduler {
    data: Mutex::new(None),
    priority: get_priority(&SchedulerType::MixedVp(CpuSet::empty(), 0, CpuSet::empty())),
};
