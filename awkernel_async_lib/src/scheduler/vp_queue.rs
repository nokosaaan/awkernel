//! The run queue operations shared by V-Fed's schedulers
//! ([`super::active_vp`], [`super::mixed_vp`], and [`super::passive_vp`]).
//! They differ only in when a CPU may take a task, which they check before
//! they call these functions.

use super::{
    perf_wake, request_preemption, start_running, ClusteredKey, ClusteredTask, ConditionalNext,
    Task, GLOBAL_WAKE_GET_MUTEX,
};
use crate::task::{PriorityInfo, PriorityValue, State, MAX_TASK_PRIORITY};
use affinity_btree_queue::{AffinityBTreeQueue, DEFAULT_MIN_DEGREE};
use alloc::sync::Arc;
use awkernel_lib::{
    cpu::{num_cpu, CpuSet, CPU_SET_WORDS},
    sync::mutex::{MCSNode, Mutex},
};

/// The key is `(absolute_deadline, u64::MAX - node_priority, wake_time)`, the
/// same order as `EDF`'s.
pub(super) type VpQueue = AffinityBTreeQueue<
    (u64, u64, u64),
    ClusteredTask<Arc<Task>>,
    DEFAULT_MIN_DEGREE,
    CPU_SET_WORDS,
>;

/// The priority of the task queued under `key`, as `wake_task` computed it.
pub(super) fn key_priority(scheduler_priority: u8, key: &ClusteredKey) -> PriorityValue {
    PriorityInfo::combine_priority(scheduler_priority, MAX_TASK_PRIORITY - key.priority.0)
}

/// The end of `wake_task`: push `task` to the run queue, and request a
/// preemption on a CPU of `cpu_set` if one is needed.
pub(super) fn enqueue(
    data: &Mutex<Option<VpQueue>>,
    task: &Arc<Task>,
    key: (u64, u64, u64),
    cpu_set: CpuSet,
    released: perf_wake::Released,
) {
    let mut node = MCSNode::new();
    let mut state = GLOBAL_WAKE_GET_MUTEX.lock(&mut node);

    perf_wake::enqueue(task, released);
    let key = {
        let mut node_inner = MCSNode::new();
        let mut data = data.lock(&mut node_inner);
        data.get_or_insert_with(|| VpQueue::new(num_cpu()))
            .push(key, cpu_set, ClusteredTask::new(task.clone()))
            .expect("V-Fed scheduler: failed to push a task")
    };

    perf_wake::decide(|| request_preemption(&mut state, task, Some(key), cpu_set.iter()));

    // Every enqueue goes through this function, including the re-wakes that
    // bypass `ArcWake::wake`, so notify the primary CPU here to wake an idle
    // worker in the set. As in the other schedulers, this is done before the
    // mutex is released, which can preempt the calling task.
    awkernel_lib::cpu::wake_cpu(0);
}

/// Mark a dequeued task as running on the calling CPU. Returns `None` if the
/// task has finished.
pub(super) fn start(mut entry: ClusteredTask<Arc<Task>>) -> Option<Arc<Task>> {
    // take() decrements the counters.
    let task = entry.take()?;
    {
        let mut node = MCSNode::new();
        let mut task_info = task.info.lock(&mut node);
        if matches!(task_info.state, State::Terminated | State::Panicked) {
            return None;
        }
        start_running(&task, &mut task_info);
    }
    Some(task)
}

/// The body of `Scheduler::get_next_if`: take the head of the run queue for
/// the calling CPU.
pub(super) fn take_head_if(
    data: &Mutex<Option<VpQueue>>,
    scheduler_priority: u8,
    pred: &dyn Fn(PriorityValue) -> bool,
) -> ConditionalNext {
    let cpu_id = awkernel_lib::cpu::cpu_id();
    let mut node = MCSNode::new();
    let mut data = data.lock(&mut node);
    let Some(queue) = (*data).as_mut() else {
        return ConditionalNext::Empty;
    };

    loop {
        let Some(key) = queue.peek_key_for_cpu(cpu_id) else {
            return ConditionalNext::Empty;
        };
        if !pred(key_priority(scheduler_priority, &key)) {
            return ConditionalNext::Rejected;
        }
        let Some((_, _, entry)) = queue.remove(&key) else {
            return ConditionalNext::Empty;
        };
        if let Some(task) = start(entry) {
            return ConditionalNext::Taken(task);
        }
    }
}

/// The body of `Scheduler::get_claimed_if`: take the entry `key`.
pub(super) fn take_claimed_if(
    data: &Mutex<Option<VpQueue>>,
    scheduler_priority: u8,
    key: &ClusteredKey,
    pred: &dyn Fn(PriorityValue) -> bool,
) -> ConditionalNext {
    if !pred(key_priority(scheduler_priority, key)) {
        return ConditionalNext::Rejected;
    }
    let mut node = MCSNode::new();
    let mut data = data.lock(&mut node);
    (*data)
        .as_mut()
        .and_then(|queue| queue.remove(key))
        .and_then(|(_, _, entry)| start(entry))
        .map_or(ConditionalNext::Empty, ConditionalNext::Taken)
}

/// Whether the calling CPU handles a preemption request, i.e. a task runs on
/// it. Otherwise, it is looking for its next task.
///
/// A task that requested a preemption takes the CPU of the lower-priority
/// task without the checks of `get_next` (the victim was chosen for it), but
/// an idle CPU always applies them.
pub(super) fn is_preempting() -> bool {
    crate::task::get_current_task(awkernel_lib::cpu::cpu_id()).is_some()
}
