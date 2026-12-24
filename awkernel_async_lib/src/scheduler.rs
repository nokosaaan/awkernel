//! Define types and trait for the Awkernel scheduler.
//! This module contains `SleepingTasks` for sleeping.
//!
//! Each scheduler is compiled only if its cargo feature `sched_*` is enabled.
//! A disabled scheduler has no variant in [`SchedulerType`], so using it is a
//! compile error. The scheduler of panicked tasks is always compiled.

use core::sync::atomic::Ordering;
use core::time::Duration;

use crate::{
    task::{
        clear_preemption_request, get_current_task, get_scheduler_type_by_task_id, get_task,
        get_task_running, set_current_task, set_need_preemption, PriorityValue, State, Task,
        TaskInfo, NUM_TASK_IN_QUEUE,
    },
    time::Instant,
};
use alloc::sync::Arc;
use awkernel_lib::{
    cpu::{num_cpu, CpuSet, NUM_MAX_CPU},
    priority_queue::HIGHEST_PRIORITY,
    sync::mutex::{MCSNode, Mutex},
    verified::delta_list::DeltaList,
};

#[cfg(not(feature = "std"))]
use alloc::boxed::Box;

pub(crate) mod active_vp;
#[cfg(any(feature = "sched_edf", feature = "sched_llft"))]
mod clustered;
pub mod dp_wrap;
#[cfg(feature = "sched_edf")]
mod edf;
#[cfg(feature = "sched_gedf")]
mod gedf;
#[cfg(feature = "sched_llft")]
mod llft;
pub(crate) mod mixed_vp;
pub(super) mod panicked;
pub(crate) mod passive_vp;
pub(crate) mod pool;
pub use pool::{check_dag_pool, global_dag_cpu_set};
#[cfg(feature = "sched_prioritized_fifo")]
mod prioritized_fifo;
#[cfg(feature = "sched_prioritized_rr")]
mod prioritized_rr;
mod vp_queue;

#[cfg(not(any(
    feature = "sched_edf",
    feature = "sched_llft",
    feature = "sched_gedf",
    feature = "sched_prioritized_fifo",
    feature = "sched_prioritized_rr"
)))]
compile_error!(
    "No scheduler is enabled. Enable at least one `sched_*` feature of awkernel_async_lib, or `sched_all`."
);

static SLEEPING: Mutex<SleepingTasks> = Mutex::new(SleepingTasks::new());

/// Type of scheduler.
/// `u8` is the priority of priority based schedulers.
/// 0 is the lowest priority and 31 is the highest priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerType {
    /// V-Fed active-VP scheduling: `(cpu_set, leading_cpu)` (see
    /// `dag_sched::policy::vfed` and `scheduler::active_vp`). `cpu_set` is
    /// a heavy DAG's dedicated active-VP group, normalized the same way as
    /// `EDF`'s; `leading_cpu` (a member of `cpu_set`) is the one
    /// core privileged to be tried first for any eligible vertex. Each
    /// core's replenishable per-job execution budget is tracked separately
    /// (`active_vp::set_initial_budget`), not carried here.
    ActiveVp(CpuSet, usize),
    /// V-Fed mixed active+passive scheduling (Theorem 4):
    /// `(active_set, leading_cpu, passive_set)` — a heavy DAG's own
    /// (possibly partial) active-VP group plus other DAGs' leftover
    /// passive-VPs pulled in to top it up (see `dag_sched::policy::vfed`'s
    /// `VFedAssignment::Heavy` with a non-empty `passive`, and
    /// `scheduler::mixed_vp`). `active_set`/`leading_cpu` are normalized and
    /// budget/leading-gated exactly like `ActiveVp`'s; `passive_set` is
    /// normalized and gated exactly like `PassiveVp`'s. Disjoint from
    /// `active_set` by construction (a DAG never borrows its own cores).
    MixedVp(CpuSet, usize, CpuSet),
    #[cfg(feature = "sched_edf")]
    /// Earliest Deadline First (EDF): `(relative_deadline, cpu_set)`.
    ///
    /// `cpu_set` is the set of cores the task may run on. It is normalized at
    /// spawn time: CPU 0 (the primary core) and any out-of-range bits are
    /// removed. If normalization leaves the set empty — e.g. an empty set, or
    /// one naming only CPU 0 or out-of-range cores — the task is **not**
    /// rejected; it falls back to all worker cores (`1..num_cpu()`) with a
    /// warning.
    ///
    /// `CpuSet::all()` gives global EDF, and a one-core set gives
    /// partitioned EDF. DAG nodes that used to run under the former GEDF
    /// (global over the DAG pool) use the DAG-pool set instead
    /// (`pool::global_dag_cpu_set`).
    EDF(u64, CpuSet),
    /// V-Fed passive-VP scheduling: `cpu_set` (see
    /// `dag_sched::policy::vfed` and `scheduler::passive_vp`) — the set of
    /// other DAGs' leftover active-VP cores this task draws on. Normalized
    /// the same way as `EDF`'s. No leading/budget concept: dispatch
    /// is gated purely by whether each core's active-VP owner is currently
    /// executing there (`passive_vp::active_vp_is_busy`).
    PassiveVp(CpuSet),
    /// DAG-Fluid's real dispatch (`dag_sched::planner` /
    /// `scheduler::dp_wrap`): `dag_id`, the DAG this node belongs to. Unlike
    /// `EDF`/`ActiveVp`, the CPU set a `DpWrap` task may run on is
    /// **not** carried here — it is looked up dynamically at dispatch time
    /// from `scheduler::dp_wrap`'s own per-CPU entitlement table, which
    /// changes at every DP-Wrap switch point (see that module's
    /// own doc). `cpu_set()`/`is_clustered()` therefore both treat this
    /// variant like any non-clustered scheduler.
    DpWrap(u32),
    #[cfg(feature = "sched_llft")]
    /// Least Latest Finish Time (LLFT): `(relative_deadline, cpu_set)`.
    ///
    /// DAG tasks are ordered by their estimated latest finish; standalone
    /// tasks use their relative deadline in microseconds. Affinity is
    /// normalized in the same way as for EDF.
    LLFT(u64, CpuSet),
    #[cfg(feature = "sched_gedf")]
    /// Global Earliest Deadline First (GEDF): `relative_deadline`.
    ///
    /// Every worker core may run the task. It orders tasks as
    /// `EDF(relative_deadline, CpuSet::all())` does, but it has its own run
    /// queue without CPU affinity, and a lower scheduler priority.
    GEDF(u64),
    #[cfg(feature = "sched_prioritized_fifo")]
    PrioritizedFIFO(u8),
    #[cfg(feature = "sched_prioritized_rr")]
    PrioritizedRR(u8),
    Panicked,
}

impl SchedulerType {
    pub const fn equals(&self, other: &Self) -> bool {
        match self {
            SchedulerType::DpWrap(_) => matches!(other, SchedulerType::DpWrap(_)),
            SchedulerType::ActiveVp(_, _) => matches!(other, SchedulerType::ActiveVp(_, _)),
            SchedulerType::MixedVp(_, _, _) => matches!(other, SchedulerType::MixedVp(_, _, _)),
            SchedulerType::PassiveVp(_) => matches!(other, SchedulerType::PassiveVp(_)),
            #[cfg(feature = "sched_edf")]
            SchedulerType::EDF(_, _) => matches!(other, SchedulerType::EDF(_, _)),
            #[cfg(feature = "sched_llft")]
            SchedulerType::LLFT(_, _) => matches!(other, SchedulerType::LLFT(_, _)),
            #[cfg(feature = "sched_gedf")]
            SchedulerType::GEDF(_) => matches!(other, SchedulerType::GEDF(_)),
            #[cfg(feature = "sched_prioritized_fifo")]
            SchedulerType::PrioritizedFIFO(_) => matches!(other, SchedulerType::PrioritizedFIFO(_)),
            #[cfg(feature = "sched_prioritized_rr")]
            SchedulerType::PrioritizedRR(_) => matches!(other, SchedulerType::PrioritizedRR(_)),
            SchedulerType::Panicked => matches!(other, SchedulerType::Panicked),
        }
    }

    /// Return the scheduler of the main task, which runs the userland.
    ///
    /// It is PrioritizedFIFO with the priority 31, the highest, by default,
    /// because the main task only starts the applications and then finishes.
    /// These environment variables change it at build time.
    ///
    /// - `AWKERNEL_SYSTEM_SCHED`: the name of the scheduler, i.e. the name of
    ///   its cargo feature without `sched_`. The services use it too.
    /// - `AWKERNEL_MAIN_PRIORITY`: the priority from 0 (lowest) to 31
    ///   (highest). The deadline-based schedulers have no fixed priority, so
    ///   they use a relative deadline of `(32 - priority) * 100` ms.
    ///
    /// The priority is compared only within the same scheduler. Between
    /// schedulers, the order of `PRIORITY_LIST` decides:
    ///
    /// - With `gedf`, `edf`, or `llft`, the main task and the services precede
    ///   every PrioritizedFIFO and PrioritizedRR task, whatever
    ///   `AWKERNEL_SERVICE_PRIORITY` is. Among the tasks of the same scheduler,
    ///   the deadline decides, so a job of an application with an earlier
    ///   deadline precedes the main task even if `AWKERNEL_MAIN_PRIORITY` is 31.
    /// - With `prioritized_rr`, every PrioritizedFIFO task precedes the main
    ///   task and the services, whatever their priorities are.
    ///
    /// The variables are evaluated when this crate is built. The build fails if
    /// one of them is invalid, or the scheduler is not enabled. Therefore,
    /// `AWKERNEL_SYSTEM_SCHED` is required if PrioritizedFIFO is disabled.
    pub const fn system_main() -> Self {
        const {
            system_scheduler(
                option_env!("AWKERNEL_SYSTEM_SCHED"),
                option_env!("AWKERNEL_MAIN_PRIORITY"),
                DEFAULT_MAIN_PRIORITY,
            )
        }
    }

    /// Return the scheduler of the services, including the shell.
    ///
    /// This is the same as [`SchedulerType::system_main`], but the priority is
    /// 16 by default, and `AWKERNEL_SERVICE_PRIORITY` sets it.
    pub const fn system_service() -> Self {
        const {
            system_scheduler(
                option_env!("AWKERNEL_SYSTEM_SCHED"),
                option_env!("AWKERNEL_SERVICE_PRIORITY"),
                DEFAULT_SERVICE_PRIORITY,
            )
        }
    }

    /// Return the priority of a fixed-priority scheduler, i.e. PrioritizedFIFO
    /// or PrioritizedRR. Returns `None` for all other scheduler variants.
    pub(crate) const fn fixed_priority(&self) -> Option<u8> {
        match self {
            #[cfg(feature = "sched_prioritized_fifo")]
            SchedulerType::PrioritizedFIFO(priority) => Some(*priority),
            #[cfg(feature = "sched_prioritized_rr")]
            SchedulerType::PrioritizedRR(priority) => Some(*priority),
            _ => None,
        }
    }

    /// Return the CPU affinity set for a clustered scheduler
    /// ([`SchedulerType::EDF`], [`SchedulerType::LLFT`],
    /// [`SchedulerType::ActiveVp`], [`SchedulerType::PassiveVp`], or
    /// [`SchedulerType::MixedVp`]).
    ///
    /// Returns `Some(set)` where `set` is the set of CPU cores (`1..num_cpu()`) the task
    /// may run on. Returns `None` for all other scheduler variants.
    ///
    /// Update this function and `with_cpu_set` when adding a new clustered
    /// scheduler; this is the single source of truth for `is_clustered`.
    pub const fn cpu_set(&self) -> Option<CpuSet> {
        match self {
            SchedulerType::ActiveVp(set, _) => Some(*set),
            SchedulerType::PassiveVp(set) => Some(*set),
            SchedulerType::MixedVp(active_set, _, passive_set) => {
                Some(active_set.union(*passive_set))
            }
            _ => self.plain_cpu_set(),
        }
    }

    /// Return the CPU affinity set of [`SchedulerType::EDF`] and
    /// [`SchedulerType::LLFT`], whose set needs only the generic
    /// normalization of `Tasks::spawn` and is replaced by `with_cpu_set`.
    /// Returns `None` for all other variants, the V-Fed ones included.
    pub(crate) const fn plain_cpu_set(&self) -> Option<CpuSet> {
        match self {
            #[cfg(feature = "sched_edf")]
            SchedulerType::EDF(_, set) => Some(*set),
            #[cfg(feature = "sched_llft")]
            SchedulerType::LLFT(_, set) => Some(*set),
            _ => None,
        }
    }

    /// True if this scheduler carries DAG light-pool work that is not bound
    /// to a CPU set (DAG-Fluid's `DpWrap`; DAG nodes under `EDF` carry the
    /// DAG-pool set themselves). Update this function when adding a further
    /// DAG-oriented global scheduler; it is the single source of truth for
    /// the DAG-pool prefix of `PRIORITY_LIST` (see `pool::is_dag_pool_core`).
    pub const fn is_dag_pool_scheduler(&self) -> bool {
        matches!(self, SchedulerType::DpWrap(_))
    }

    /// Replace the CPU affinity set that `plain_cpu_set` returns. The other
    /// scheduler variants are returned as they are.
    #[cfg_attr(
        not(any(feature = "sched_edf", feature = "sched_llft")),
        allow(unused_variables)
    )]
    pub(crate) const fn with_cpu_set(self, cpu_set: CpuSet) -> Self {
        match self {
            #[cfg(feature = "sched_edf")]
            SchedulerType::EDF(deadline, _) => SchedulerType::EDF(deadline, cpu_set),
            #[cfg(feature = "sched_llft")]
            SchedulerType::LLFT(deadline, _) => SchedulerType::LLFT(deadline, cpu_set),
            other => other,
        }
    }

    /// True if this is a clustered scheduler, i.e. one whose tasks carry a
    /// CPU affinity set. The clustered schedulers form the prefix of
    /// `PRIORITY_LIST`.
    pub const fn is_clustered(&self) -> bool {
        self.cpu_set().is_some()
    }
}

/// The default priority of the main task.
const DEFAULT_MAIN_PRIORITY: u8 = HIGHEST_PRIORITY;

/// The default priority of the services. It is in the middle, so that an
/// application can choose a higher or a lower one.
const DEFAULT_SERVICE_PRIORITY: u8 = 16;

/// Return the scheduler `name` with `priority`. Both are the values of the
/// environment variables, and an empty one counts as unset. An unset
/// `priority` is `default_priority`.
///
/// # Panics
///
/// Panics if a value is invalid, or the scheduler is not enabled. This is
/// called in a constant, so that the build fails instead.
const fn system_scheduler(
    name: Option<&str>,
    priority: Option<&str>,
    default_priority: u8,
) -> SchedulerType {
    let priority = match priority {
        None => default_priority,
        Some(priority) if priority.is_empty() => default_priority,
        Some(priority) => match u8::from_str_radix(priority, 10) {
            Ok(priority) if priority <= HIGHEST_PRIORITY => priority,
            _ => panic!(
                "MAIN_PRIORITY and SERVICE_PRIORITY (AWKERNEL_*_PRIORITY) must be between 0 and 31."
            ),
        },
    };

    let name = match name {
        Some(name) if !name.is_empty() => name,
        _ => {
            if cfg!(not(feature = "sched_prioritized_fifo")) {
                panic!(
                    "PrioritizedFIFO, the default scheduler of the main task and the services, is not enabled. Set SYSTEM_SCHED (AWKERNEL_SYSTEM_SCHED) to an enabled scheduler."
                );
            }
            "prioritized_fifo"
        }
    };

    match name.as_bytes() {
        #[cfg(feature = "sched_prioritized_fifo")]
        b"prioritized_fifo" => SchedulerType::PrioritizedFIFO(priority),
        #[cfg(feature = "sched_prioritized_rr")]
        b"prioritized_rr" => SchedulerType::PrioritizedRR(priority),
        #[cfg(feature = "sched_gedf")]
        b"gedf" => SchedulerType::GEDF(system_relative_deadline(priority)),
        #[cfg(feature = "sched_edf")]
        b"edf" => SchedulerType::EDF(system_relative_deadline(priority), CpuSet::all()),
        #[cfg(feature = "sched_llft")]
        b"llft" => SchedulerType::LLFT(system_relative_deadline(priority), CpuSet::all()),
        _ => panic!(
            "SYSTEM_SCHED (AWKERNEL_SYSTEM_SCHED) must be an enabled scheduler: edf, llft, gedf, prioritized_fifo, or prioritized_rr."
        ),
    }
}

/// The relative deadline in microseconds that `system_scheduler` uses for
/// `priority`.
///
/// # Panics
///
/// Panics on 32-bit targets. `PriorityInfo` has only 24 bits for the priority
/// of a task there, which cannot hold an absolute deadline.
#[cfg(any(feature = "sched_edf", feature = "sched_llft", feature = "sched_gedf"))]
const fn system_relative_deadline(priority: u8) -> u64 {
    if cfg!(target_pointer_width = "32") {
        panic!("SYSTEM_SCHED (AWKERNEL_SYSTEM_SCHED) must be prioritized_fifo or prioritized_rr on 32-bit targets.");
    }

    const UNIT: u64 = 100_000;
    (HIGHEST_PRIORITY - priority + 1) as u64 * UNIT
}

/// # Priority
///
/// `priority()` returns the priority of the scheduler for preemption.
///
/// - The highest priority.
///   - DAG-Fluid's `DpWrap` scheduler (the DAG-pool prefix, see
///     `is_dag_pool_scheduler`). Highest so that no other task can take a
///     core away from a DP-Wrap slot: the fluid schedule hands out exact
///     amounts of CPU time per slot, and any task that preempts a slot's
///     node eats into time the plan already gave to that node.
/// - The second highest priority.
///   - Active-VP scheduler (V-Fed).
/// - The third highest priority.
///   - Mixed active+passive-VP scheduler (V-Fed, Theorem 4). Below
///     `ActiveVp` so a mixed task can never preempt a core's *true*
///     active-VP owner when running there as a mere borrower; above
///     the rest because on its own (possibly partial) active-VP cores it is
///     servicing the same heavy-DAG obligation `ActiveVp` does. Relative
///     order versus `EDF`/`PassiveVp` below has no live scenario to matter
///     for: a specific core is claimed by at most one active-VP owner and
///     lent to at most one passive/mixed borrower at a time (see
///     `dag_sched::policy::vfed`'s pool semantics).
/// - The fourth highest priority.
///   - EDF scheduler (clustered, partitioned, and global over a set).
/// - The fifth highest priority.
///   - LLFT scheduler (clustered, like EDF).
/// - The sixth highest priority.
///   - Passive-VP scheduler (V-Fed). Below `EDF`/`LLFT` because a passive-VP's
///     whole premise is "leftover capacity", lower priority than any
///     exclusive cluster reservation elsewhere.
/// - The seventh highest priority.
///   - GEDF scheduler.
/// - The eighth highest priority.
///   - Prioritized FIFO scheduler.
/// - The ninth highest priority.
///   - Prioritized Round-Robin scheduler.
/// - The lowest priority.
///   - Panicked scheduler.
///
/// The disabled schedulers are left out, and the order of the others is kept.
///
/// The list is laid out as the DAG-pool prefix, then the clustered block,
/// then the regular-pool tail; `runnable_schedulers` relies on that layout
/// (checked at compile time below).
static PRIORITY_LIST: &[SchedulerType] = &[
    SchedulerType::DpWrap(0),
    SchedulerType::ActiveVp(CpuSet::empty(), 0),
    SchedulerType::MixedVp(CpuSet::empty(), 0, CpuSet::empty()),
    #[cfg(feature = "sched_edf")]
    SchedulerType::EDF(0, CpuSet::empty()),
    #[cfg(feature = "sched_llft")]
    SchedulerType::LLFT(0, CpuSet::empty()),
    SchedulerType::PassiveVp(CpuSet::empty()),
    #[cfg(feature = "sched_gedf")]
    SchedulerType::GEDF(0),
    #[cfg(feature = "sched_prioritized_fifo")]
    SchedulerType::PrioritizedFIFO(0),
    #[cfg(feature = "sched_prioritized_rr")]
    SchedulerType::PrioritizedRR(0),
    SchedulerType::Panicked,
];

/// Return the number of DAG-pool schedulers (currently just `DpWrap`) at the
/// head of `PRIORITY_LIST`.
const fn get_num_dag_pool_schedulers() -> usize {
    let mut count = 0;
    while count < PRIORITY_LIST.len() && PRIORITY_LIST[count].is_dag_pool_scheduler() {
        count += 1;
    }
    count
}

/// Return the number of clustered schedulers, which follow the DAG-pool
/// prefix of `PRIORITY_LIST`.
const fn get_num_clustered_schedulers() -> usize {
    let start = get_num_dag_pool_schedulers();
    let mut count = 0;
    while start + count < PRIORITY_LIST.len() && PRIORITY_LIST[start + count].is_clustered() {
        count += 1;
    }
    count
}

/// The clustered block of `PRIORITY_LIST`.
fn clustered_schedulers() -> &'static [SchedulerType] {
    let start = get_num_dag_pool_schedulers();
    &PRIORITY_LIST[start..start + get_num_clustered_schedulers()]
}

/// The regular-pool tail of `PRIORITY_LIST`.
fn regular_schedulers() -> &'static [SchedulerType] {
    &PRIORITY_LIST[get_num_dag_pool_schedulers() + get_num_clustered_schedulers()..]
}

// `runnable_schedulers` relies on `PRIORITY_LIST` being the DAG-pool prefix, then
// the clustered block, then a tail of neither. Reject any reorder at compile
// time.
const _: () = {
    let mut i = get_num_dag_pool_schedulers() + get_num_clustered_schedulers();
    while i < PRIORITY_LIST.len() {
        assert!(
            !PRIORITY_LIST[i].is_clustered() && !PRIORITY_LIST[i].is_dag_pool_scheduler(),
            "PRIORITY_LIST must be the DAG-pool prefix, then the clustered block, then the rest"
        );
        i += 1;
    }
};

/// When false, no scheduler requests preemption, and `wake_task` only enqueues the woken task.
/// `no_preempt` compiles out the IPI handler that performs the preemption.
pub(crate) const PREEMPTION_ENABLED: bool = cfg!(not(feature = "no_preempt"));

/// The state shared by `wake_task` and `get_next` of all schedulers.
pub(crate) struct SchedState {
    /// `claim[cpu]` is the request of the highest priority among the
    /// preemption requests made on `cpu` and not handled yet.
    ///
    /// A woken task always goes to its run queue, and the preemption IPI
    /// only tells the CPU to examine the run queues again. The claim makes
    /// consecutive wakes choose different CPUs: a CPU counts as running a
    /// task of the claimed priority until it handles the request.
    ///
    /// A claim is cleared when the CPU chooses its task again with
    /// `GLOBAL_WAKE_GET_MUTEX` held, i.e. in `get_next_task()` and
    /// `get_next_task_if()`. A claim can be stale: another CPU may have
    /// taken the task that made it. The CPU then examines the whole run
    /// queues, so no task is missed.
    ///
    /// A claim remains while the CPU runs no task, until `get_next_task()`
    /// handles it before the CPU runs a task again. The CPU still counts as
    /// running a task of the claimed priority then, because it takes the
    /// claimant first. A task of a higher priority woken in the meantime
    /// therefore replaces the claim, and does not wait for the claimant.
    /// No claim is made on an idle CPU that holds none.
    claim: [Option<Claim>; NUM_MAX_CPU],
}

/// The key of an entry of the run queue of a clustered scheduler:
/// `(ordering_time, tie_break, wake_time)` and the sequence number given by the queue.
pub(crate) type ClusteredKey = affinity_btree_queue::PriorityKey<(u64, u64, u64)>;

/// A preemption request that a CPU has not handled yet.
struct Claim {
    /// The priority of the task for which the preemption was requested.
    priority: PriorityValue,

    /// The task that made the claim. `None` if the claim was made by the
    /// tick of the PrioritizedRR scheduler, which requests a preemption for
    /// the head of the run queues and not for a particular task.
    claimant: Option<Claimant>,
}

/// A task that made a claim.
///
/// A CPU holds one claim. When a task of a higher priority claims a CPU that
/// already holds the claim of another task, that task loses its claim. This
/// can leave it waiting although it preempts a task on another CPU: a
/// clustered task claims a CPU of its set even if a CPU outside the set runs
/// a task of a lower priority. A claimant that loses its claim therefore
/// requests a preemption again.
///
/// The tasks of a clustered scheduler have CPU affinity, so it also matters
/// which CPU takes which task. Suppose T1 (CPUs {1, 2}, the earlier
/// deadline) claims CPU 1 and T2 (CPU {2}) claims CPU 2. If CPU 2 took T1,
/// the head of the run queue for it, T2 would wait for T1 while CPU 1 keeps
/// running a task of a lower priority. A CPU therefore takes the clustered
/// task that claimed it, if that task is still in the run queue, before it
/// examines the head of the run queues.
///
/// The other schedulers have no affinity. Every CPU sees the same head of
/// their run queues, so a CPU takes the head and not the claimant.
struct Claimant {
    task: Arc<Task>,

    /// The key of `task` in the run queue if it is a clustered task. A task
    /// that is dequeued and woken again gets another key, so a stale
    /// claimant is not found in the queue.
    key: Option<ClusteredKey>,
}

/// For exclusion execution of `wake_task` and `get_next` across all schedulers.
/// In order to resolve priority inversion in multiple priority-based schedulers,
/// the decision to preempt, dequeuing, enqueuing, and updating of RUNNING must be executed exclusively.
static GLOBAL_WAKE_GET_MUTEX: Mutex<SchedState> = Mutex::new(SchedState {
    claim: [const { None }; NUM_MAX_CPU],
});

/// Request a preemption for `task`, which the caller has just pushed to its
/// run queue, if it must preempt a running task. `cpus` is the set of CPUs
/// `task` may run on, and `key` is the key of `task` in the run queue if it
/// is a clustered task.
///
/// The victim is the CPU among `cpus` whose task has the lowest priority,
/// where a CPU with a pending request counts as running a task of the
/// claimed priority (see [`SchedState`]). This holds even if the CPU runs no
/// task, because it takes the claimant first when it chooses its next task.
/// Idle CPUs without a request are skipped: an idle CPU takes the task from
/// the run queue by itself, and the request is sent anyway because a
/// sleeping CPU is woken only through the primary CPU. Whichever CPU is
/// first takes the task, and the other one finds nothing to do.
///
/// `task` stays in the run queue. The victim dequeues it, or the head of the
/// run queues, in `get_next_task_if()` if that task preempts its running
/// task at that time.
///
/// If the request replaces the claim of another task, a preemption is
/// requested again for that task (see [`Claimant`]).
fn request_preemption(
    state: &mut SchedState,
    task: &Arc<Task>,
    key: Option<ClusteredKey>,
    cpus: impl Iterator<Item = usize>,
) {
    if !PREEMPTION_ENABLED {
        return;
    }

    let mut displaced = claim_victim(state, task, key, cpus);

    // Each claimant has a lower priority than the task that displaced it,
    // and a CPU holds one claim, so this loop ends within the number of the
    // CPUs.
    while let Some(claimant) = displaced {
        displaced = claim_victim_of(state, claimant);
    }
}

/// Request a preemption again for `claimant`, which has lost its claim.
///
/// Returns the task whose claim was replaced.
fn claim_victim_of(state: &mut SchedState, claimant: Claimant) -> Option<Claimant> {
    let Claimant { task, key } = claimant;

    match task.cpu_set {
        Some(cpu_set) => claim_victim(state, &task, key, cpu_set.iter()),
        None => match task.dpwrap_dag() {
            // The entitlement can have moved since the task was woken.
            Some(dag_id) => claim_victim(state, &task, key, dp_wrap::entitled_cpus(dag_id)),
            None => claim_victim(state, &task, key, regular_cpus()),
        },
    }
}

/// Choose the victim of `task` among `cpus`, and if `task` preempts it,
/// record the claim and send the request.
///
/// Returns the task whose claim was replaced.
fn claim_victim(
    state: &mut SchedState,
    task: &Arc<Task>,
    key: Option<ClusteredKey>,
    cpus: impl Iterator<Item = usize>,
) -> Option<Claimant> {
    let priority = task.priority.value();
    let scheduler = get_scheduler(&task.scheduler_name());

    // (CPU ID, effective priority)
    let mut victim: Option<(usize, PriorityValue)> = None;

    for cpu_id in cpus {
        let running_id = get_task_running(cpu_id).task_id;

        // If the task has already been running, preempt is not required.
        if running_id == task.id {
            return None;
        }

        if running_id == 0 && scheduler.leaves_task_to_idle_cpu() {
            return None;
        }

        // A running task that is missing from the task table finished after
        // the read above, so this CPU counts as idle too.
        let running = if running_id == 0 {
            None
        } else {
            get_task(running_id)
        };

        let effective = match (running, &state.claim[cpu_id]) {
            (Some(running), Some(claim)) => running.priority.value().max(claim.priority),
            (Some(running), None) => running.priority.value(),

            // The CPU has finished its task and has not chosen the next one
            // yet. It counts as running a task of the claimed priority,
            // because `get_next_task()` takes a clustered claimant first,
            // and otherwise the head of the run queues, which is not lower
            // than a claimant still in the queue. If this CPU were skipped,
            // a task woken now would not claim it, and could wait for the
            // claimant of a lower priority.
            (None, Some(claim)) => claim.priority,

            // An idle CPU without a claim takes the task from the run queue
            // by itself.
            (None, None) => continue,
        };

        match victim {
            Some((_, lowest)) if effective >= lowest => (),
            _ => victim = Some((cpu_id, effective)),
        }
    }

    let (victim_cpu, effective) = victim?;

    // Only a strictly higher priority (scheduler priority, then task
    // priority; see `PriorityInfo`) preempts. Within a priority level the
    // schedulers are FIFO (PrioritizedFIFO, EDF/GEDF on equal deadlines) or
    // rotate by their own time quantum (PrioritizedRR), so a task woken
    // while an equal-priority task is running waits in the run queue
    // instead of displacing it. The quantum rotation is requested by
    // `PrioritizedRRScheduler::invoke_preemption_tick`.
    if priority <= effective {
        return None;
    }

    let claimant = Some(Claimant {
        task: task.clone(),
        key,
    });

    let replaced = state.claim[victim_cpu].replace(Claim { priority, claimant });
    send_preemption_request(victim_cpu);

    replaced.and_then(|claim| claim.claimant)
}

/// Tell `cpu_id` to examine the run queues again.
///
/// `GLOBAL_WAKE_GET_MUTEX` must be held by the caller (see
/// `set_need_preemption`).
fn send_preemption_request(cpu_id: usize) {
    let preempt_irq = awkernel_lib::interrupt::get_preempt_irq();
    set_need_preemption(cpu_id);

    // The error is not logged, because the logger can be the caller. A missing
    // interrupt controller is reported by `interrupt::sanity_check()`.
    let _ = awkernel_lib::interrupt::send_ipi(preempt_irq, cpu_id as u32);
}

/// # Implementing a clustered scheduler
///
/// A clustered scheduler keeps tasks that may run only on a subset of CPUs.
/// Use [`clustered::ClusteredScheduler`] to share the affinity-aware queue,
/// clustered-task accounting, and queued CPU mask implementation. Implement
/// [`clustered::ClusteredOrdering`] to identify the scheduler type and define
/// how ready tasks are ordered.
///
/// The scheduler type must still be placed in the clustered block of
/// `PRIORITY_LIST` (after the DAG-pool prefix) and matched by
/// [`SchedulerType::is_clustered`]. The block requirement is checked at
/// compile time.
pub(crate) trait Scheduler {
    /// Enqueue an executable task.
    /// The enqueued task will be taken by `get_next()`.
    fn wake_task(&self, task: Arc<Task>);

    /// Get the next executable task.
    /// The dequeued task is marked as running on the calling CPU.
    fn get_next(&self) -> Option<Arc<Task>>;

    /// Dequeue the task at the head of the run queue for the calling CPU,
    /// but only if `pred` accepts the priority of that task. A rejected task
    /// stays at the head of the run queue. As `get_next()` does, the
    /// dequeued task is marked as running on the calling CPU.
    ///
    /// The check and the dequeue must be done without releasing the lock of
    /// the run queue, so that the dequeued task is the one `pred` accepted.
    ///
    /// `pred` must be monotonic: if it rejects a priority, it rejects every
    /// lower priority too. An implementation may therefore call it for a
    /// finished task that is still at the head of the run queue.
    ///
    /// A scheduler whose tasks must never be taken that way returns
    /// [`ConditionalNext::Empty`].
    ///
    /// Only the preemption, the tick of the PrioritizedRR scheduler, and
    /// `get_next()` of the GEDF scheduler use this.
    #[cfg_attr(
        all(
            feature = "no_preempt",
            not(any(feature = "sched_gedf", feature = "sched_prioritized_rr"))
        ),
        allow(dead_code)
    )]
    fn get_next_if(&self, pred: &dyn Fn(PriorityValue) -> bool) -> ConditionalNext;

    /// Dequeue the entry `key` of the run queue, which made a claim on the
    /// calling CPU (see [`Claimant`]), but only if `pred` accepts its
    /// priority. As `get_next()` does, the dequeued task is marked as
    /// running on the calling CPU.
    ///
    /// Returns [`ConditionalNext::Empty`] if the entry is no longer in the
    /// run queue, or if its task has finished. `pred` can be called for an
    /// entry that is no longer in the run queue.
    ///
    /// Only clustered schedulers make such a claim, and they must override
    /// this.
    fn get_claimed_if(
        &self,
        _key: &ClusteredKey,
        _pred: &dyn Fn(PriorityValue) -> bool,
    ) -> ConditionalNext {
        ConditionalNext::Empty
    }

    /// If true, no preemption is requested for a woken task while one of the
    /// CPUs it may run on is idle: that CPU takes the task from the run
    /// queue. The DAG schedulers whose CPUs have an owner (V-Fed, DAG-Fluid)
    /// need this, e.g. to leave a node to the idle leading core of its
    /// active-VP group.
    fn leaves_task_to_idle_cpu(&self) -> bool {
        false
    }

    /// Get the scheduler name.
    fn scheduler_name(&self) -> SchedulerType;

    #[allow(dead_code)] // TODO: to be removed
    fn priority(&self) -> u8;

    /// The set of CPUs that have at least one queued task eligible to run on
    /// them. Non-clustered schedulers use the default (empty) implementation;
    /// clustered schedulers must override it.
    fn queued_cpu_mask(&self) -> CpuSet {
        CpuSet::empty()
    }
}

/// Return the union of [`Scheduler::queued_cpu_mask`] over all clustered
/// schedulers: the exact set of CPUs for which a clustered task is queued.
pub(crate) fn clustered_queued_cpu_mask() -> CpuSet {
    let mut mask = CpuSet::empty();
    for scheduler_type in clustered_schedulers() {
        mask = mask.union(get_scheduler(scheduler_type).queued_cpu_mask());
    }
    mask
}

/// Get the next executable task.
#[inline]
pub(crate) fn get_next_task() -> Option<Arc<Task>> {
    let task = take_next_task();

    // `take_next_task` has released the locks (see `dp_wrap::overrun`).
    dp_wrap::overrun::arm_deferred();

    // `run_main` takes the task when it looks for its next task (route
    // `queue` of the scheduling path).
    #[cfg(feature = "perf_report")]
    if let Some(task) = &task {
        task.dispatch_stamps
            .on_dequeue(crate::task::perf::report::Route::Queue);
    }

    task
}

/// The body of [`get_next_task`].
#[inline]
fn take_next_task() -> Option<Arc<Task>> {
    let cpu_id = awkernel_lib::cpu::cpu_id();
    // DAG-Fluid switch latency breakdown (idle path, `perf_timeline` only): no-ops
    // unless this CPU has an open switch record.
    dp_wrap::dp_switch::measure::mark(cpu_id, dp_wrap::dp_switch::measure::ENTERED);

    let mut node = MCSNode::new();
    dp_wrap::dp_switch::measure::mark(cpu_id, dp_wrap::dp_switch::measure::PRE_LOCK);
    let mut state = GLOBAL_WAKE_GET_MUTEX.lock(&mut node);
    dp_wrap::dp_switch::measure::mark(cpu_id, dp_wrap::dp_switch::measure::WAKE_LOCK);

    // This CPU chooses its task now, so a preemption requested on it has
    // nothing left to do. The task that claimed this CPU is taken first
    // (see `Claimant`).
    let claim = withdraw_preemption_request(&mut state, cpu_id);

    if let Some(Claimant {
        task,
        key: Some(key),
    }) = claim.and_then(|claim| claim.claimant)
    {
        let scheduler = get_scheduler(&task.scheduler_name());
        if let ConditionalNext::Taken(task) = scheduler.get_claimed_if(&key, &|_| true) {
            return Some(task);
        }
    }

    runnable_schedulers(cpu_id).find_map(|scheduler_type| get_scheduler(scheduler_type).get_next())
}

/// The schedulers whose run queues `cpu_id` may take a task from now, in the
/// order of their priorities. `GLOBAL_WAKE_GET_MUTEX` must be held.
///
/// - The DAG pool (`DpWrap`, the highest priority), on a DAG-pool core (see
///   `pool::is_dag_pool_core`). Its own queue counter
///   (`task::NUM_DAG_POOL_TASK_IN_QUEUE`) skips it in builds and moments
///   without a ready DAG-Fluid node.
/// - The clustered schedulers, while a clustered task is queued. The counter
///   is global: it may be non-zero even when no queued clustered task is
///   runnable on this CPU. That is fine because the run queues fail fast
///   (they check the root affinity mask in O(1)).
/// - The regular pool (GEDF/PrioritizedFIFO/RR/Panicked), on a regular-pool
///   core. While the pool split is inactive (too few workers), every worker
///   is both a DAG-pool and a regular-pool core.
///
/// A CPU reserved by a clustered task's cpu_set (see
/// `task::is_cpu_reserved`), e.g. a Federated heavy DAG's exclusive cluster,
/// only runs clustered tasks, even while its clustered queue is momentarily
/// empty. Otherwise unrelated traffic could occupy a core another DAG's
/// schedulability analysis already counted on being exclusive.
fn runnable_schedulers(cpu_id: usize) -> impl Iterator<Item = &'static SchedulerType> {
    let reserved = crate::task::is_cpu_reserved(cpu_id);

    let dag_pool = if !reserved
        && pool::is_dag_pool_core(cpu_id)
        && crate::task::NUM_DAG_POOL_TASK_IN_QUEUE.load(Ordering::Relaxed) > 0
    {
        &PRIORITY_LIST[..get_num_dag_pool_schedulers()]
    } else {
        &[]
    };

    let clustered = if crate::task::NUM_CLUSTERED_TASKS_IN_QUEUE.load(Ordering::Relaxed) > 0 {
        clustered_schedulers()
    } else {
        &[]
    };

    let regular = if !reserved && pool::is_regular_pool_core(cpu_id) {
        regular_schedulers()
    } else {
        &[]
    };

    dag_pool.iter().chain(clustered).chain(regular)
}

/// For the unit tests, which poll tasks on a thread that counts as CPU 0:
/// take the next PrioritizedFIFO task, which CPU 0 may not take in the kernel.
/// The other queues belong to the tests of their schedulers.
#[cfg(all(test, feature = "std"))]
pub(crate) fn get_next_fifo_task_for_test() -> Option<Arc<Task>> {
    let mut node = MCSNode::new();
    let _state = GLOBAL_WAKE_GET_MUTEX.lock(&mut node);
    get_scheduler(&SchedulerType::PrioritizedFIFO(0)).get_next()
}

/// The CPUs that may run a regular (non-DAG) task: the regular-pool cores
/// that are not reserved by clustered tasks (see [`runnable_schedulers`]).
/// No other CPU may be the victim of such a task.
fn regular_cpus() -> impl Iterator<Item = usize> {
    (1..num_cpu())
        .filter(|&cpu| pool::is_regular_pool_core(cpu) && !crate::task::is_cpu_reserved(cpu))
}

/// The hooks of the perf report (`perf_report`) on the wake path of the DAG
/// schedulers. Without `perf_report` they do nothing.
///
/// A wake calls [`begin`](perf_wake::begin) before it computes the deadline
/// of the task (which may release a DAG job, see
/// `dag::calculate_and_update_dag_deadline`), [`take`](perf_wake::take)
/// right after it in the same critical section, then
/// [`enqueue`](perf_wake::enqueue) where it queues the task, and
/// [`decide`](perf_wake::decide) around its `request_preemption`, if any.
pub(crate) mod perf_wake {
    use crate::task::Task;

    /// The job that a wake released, if any.
    #[cfg(feature = "perf_report")]
    pub(crate) type Released = Option<crate::task::perf::report::Release>;
    /// Nothing to carry without `perf_report`.
    #[cfg(not(feature = "perf_report"))]
    #[derive(Clone, Copy)]
    pub(crate) struct Released;

    #[cfg(feature = "perf_report")]
    #[inline(always)]
    fn now_ns() -> u64 {
        u64::try_from(awkernel_lib::delay::uptime_nano()).unwrap_or(u64::MAX)
    }

    /// Forget the job released on this CPU before the deadline is computed.
    #[inline(always)]
    pub(crate) fn begin() {
        #[cfg(feature = "perf_report")]
        crate::task::perf::report::clear_release();
    }

    /// The job that the deadline computation since [`begin`] released.
    #[inline(always)]
    pub(crate) fn take() -> Released {
        #[cfg(feature = "perf_report")]
        {
            crate::task::perf::report::take_release()
        }
        #[cfg(not(feature = "perf_report"))]
        {
            Released
        }
    }

    /// `task` enters the ready set of its scheduler now: stamp its enqueue,
    /// and the enqueue of the job's source if this wake released a job.
    #[inline(always)]
    pub(crate) fn enqueue(task: &Task, released: Released) {
        #[cfg(feature = "perf_report")]
        {
            let now = now_ns();
            task.dispatch_stamps.on_enqueue(now);
            if let Some(release) = released {
                crate::task::perf::report::on_source_enqueue(release, now);
            }
        }
        #[cfg(not(feature = "perf_report"))]
        let _ = (task, released);
    }

    /// Run `decide` (`request_preemption`) and record its time as the
    /// preemption decision.
    #[inline(always)]
    pub(crate) fn decide(decide: impl FnOnce()) {
        #[cfg(feature = "perf_report")]
        {
            let start = now_ns();
            decide();
            crate::task::perf::report::record_latency(
                crate::task::perf::report::Latency::PreemptionDecision,
                now_ns().saturating_sub(start),
            );
        }
        #[cfg(not(feature = "perf_report"))]
        decide()
    }
}

/// The result of [`Scheduler::get_next_if`].
pub(crate) enum ConditionalNext {
    /// The run queue has no executable task.
    Empty,

    /// The head of the run queue was rejected and is left in the queue.
    #[cfg_attr(feature = "no_preempt", allow(dead_code))]
    Rejected,

    /// The head of the run queue was accepted and dequeued.
    Taken(Arc<Task>),
}

/// Withdraw the preemption request on `cpu_id`, which chooses its task
/// again with `GLOBAL_WAKE_GET_MUTEX` held. Returns the claim on `cpu_id`.
fn withdraw_preemption_request(state: &mut SchedState, cpu_id: usize) -> Option<Claim> {
    clear_preemption_request(cpu_id);
    state.claim[cpu_id].take()
}

/// Dequeue the next executable task for the calling CPU only if `pred`
/// accepts its priority. This handles a preemption request on the calling
/// CPU, and the request is withdrawn.
///
/// The task that claimed the calling CPU is examined first if it is a
/// clustered task (see [`Claimant`]). If it is no longer in the run queue,
/// or `pred` rejects it, the head of the run queues is examined in the order
/// of the priorities of the schedulers, except that panicked tasks are never
/// taken. If `pred` rejects the head too, the run queues are left untouched,
/// so the task keeps its position in the queue, and `None` is returned.
///
/// The dequeued task is marked as running on the calling CPU, and its time
/// quantum is started, before `GLOBAL_WAKE_GET_MUTEX` is released.
///
/// `pred` must be monotonic (see [`Scheduler::get_next_if`]). It is called
/// with `GLOBAL_WAKE_GET_MUTEX` and the lock of the run queue held.
#[cfg(not(feature = "no_preempt"))]
pub(crate) fn get_next_task_if(pred: impl Fn(PriorityValue) -> bool) -> Option<Arc<Task>> {
    let mut node = MCSNode::new();
    let mut state = GLOBAL_WAKE_GET_MUTEX.lock(&mut node);

    let cpu_id = awkernel_lib::cpu::cpu_id();
    let claim = withdraw_preemption_request(&mut state, cpu_id);

    let mut rejected = None;

    if let Some(Claimant {
        task,
        key: Some(key),
    }) = claim.and_then(|claim| claim.claimant)
    {
        let scheduler = get_scheduler(&task.scheduler_name());
        match scheduler.get_claimed_if(&key, &pred) {
            ConditionalNext::Empty => (),
            ConditionalNext::Rejected => {
                rejected = Some(Claimant {
                    task,
                    key: Some(key),
                })
            }
            ConditionalNext::Taken(task) => return Some(task),
        }
    }

    let mut next = None;

    for scheduler_type in runnable_schedulers(cpu_id) {
        match get_scheduler(scheduler_type).get_next_if(&pred) {
            ConditionalNext::Empty => (),
            ConditionalNext::Rejected => break,
            ConditionalNext::Taken(task) => {
                next = Some(task);
                break;
            }
        }
    }

    // The claimant does not preempt the task that this CPU runs now, and it
    // has lost its claim. Another CPU of its set may run a task of a lower
    // priority, so request a preemption for it again. This is done after
    // `next` is stored as the running task of this CPU.
    let mut displaced = rejected;
    while let Some(claimant) = displaced {
        displaced = claim_victim_of(&mut state, claimant);
    }

    next
}

/// Make `next`, which is in no run queue, the running task of the calling
/// CPU regardless of its priority. This is for a DAG-Fluid switch (see
/// `dp_wrap::dp_switch`), which chooses the task to run by itself.
///
/// The preemption request on this CPU is withdrawn as in
/// `get_next_task_if()`, and requested again for the task that claimed it.
#[cfg(not(feature = "no_preempt"))]
pub(crate) fn run_successor(next: &Arc<Task>) {
    let mut node = MCSNode::new();
    let mut state = GLOBAL_WAKE_GET_MUTEX.lock(&mut node);

    let claim = withdraw_preemption_request(&mut state, awkernel_lib::cpu::cpu_id());

    {
        let mut node = MCSNode::new();
        let mut task_info = next.info.lock(&mut node);
        start_running(next, &mut task_info);
    }

    let mut displaced = claim.and_then(|claim| claim.claimant);
    while let Some(claimant) = displaced {
        displaced = claim_victim_of(&mut state, claimant);
    }
}

/// True if `task` is a PrioritizedRR task that has used up its time quantum.
#[cfg(all(not(feature = "no_preempt"), feature = "sched_prioritized_rr"))]
pub(crate) fn rr_quantum_expired(task: &Task) -> bool {
    matches!(task.scheduler_name(), SchedulerType::PrioritizedRR(_))
        && prioritized_rr::SCHEDULER.quantum_expired(task)
}

/// No task has a time quantum without the PrioritizedRR scheduler.
#[cfg(all(not(feature = "no_preempt"), not(feature = "sched_prioritized_rr")))]
pub(crate) fn rr_quantum_expired(_task: &Task) -> bool {
    false
}

/// Return the priority of the task that `get_next_task()` would return on
/// the primary CPU, without dequeuing it. Panicked tasks are ignored.
///
/// Only the regular-pool schedulers are examined: the primary CPU is in the
/// CPU set of no clustered task and not in the DAG pool, so it finds no task
/// in the other run queues.
///
/// `GLOBAL_WAKE_GET_MUTEX` must be held by the caller, which `_state`
/// witnesses.
#[cfg(feature = "sched_prioritized_rr")]
fn peek_next_task_priority(_state: &SchedState) -> Option<PriorityValue> {
    let head = core::cell::Cell::new(None);

    // A predicate that rejects everything leaves the run queues untouched
    // and reports the priority of the first head it is asked about.
    let record = |priority| {
        head.set(Some(priority));
        false
    };

    for scheduler_type in regular_schedulers() {
        match get_scheduler(scheduler_type).get_next_if(&record) {
            ConditionalNext::Empty => (),
            ConditionalNext::Rejected => break,
            ConditionalNext::Taken(_) => {
                unreachable!("a predicate that rejects every priority dequeued a task")
            }
        }
    }

    head.get()
}

/// Mark `task`, which has just been dequeued by `Scheduler::get_next_if`, as
/// running on the calling CPU. `task_info` is the locked information of
/// `task`, and the task must not be finished.
///
/// The time quantum is started here too: the task does not pass through
/// `Scheduler::get_next()`, and `run_main` updates the time only after the
/// task has become visible as the running task. A stale time would let the
/// PrioritizedRR quantum rotate the task out before it runs.
fn start_running(task: &Task, task_info: &mut TaskInfo) {
    task_info.state = State::Running;
    task_info.update_last_executed();
    set_current_task(awkernel_lib::cpu::cpu_id(), task.id);
}

/// A run queue without CPU affinity, as [`take_head_if`] uses it.
#[cfg(any(
    feature = "sched_gedf",
    feature = "sched_prioritized_fifo",
    feature = "sched_prioritized_rr"
))]
trait HeadQueue {
    /// Return the task at the head of the queue without removing it.
    fn head(&self) -> Option<&Arc<Task>>;

    /// Remove the task that `head` returns.
    fn remove_head(&mut self);
}

/// The body of [`Scheduler::get_next_if`] for the schedulers whose run queue
/// has no CPU affinity.
///
/// Finished tasks at the head of the queue are discarded as `get_next()`
/// does. The lock of the run queue must be held by the caller.
#[cfg(any(
    feature = "sched_gedf",
    feature = "sched_prioritized_fifo",
    feature = "sched_prioritized_rr"
))]
fn take_head_if(
    queue: &mut impl HeadQueue,
    pred: &dyn Fn(PriorityValue) -> bool,
) -> ConditionalNext {
    loop {
        let Some(task) = queue.head().cloned() else {
            return ConditionalNext::Empty;
        };

        let mut node = MCSNode::new();
        let mut task_info = task.info.lock(&mut node);

        if matches!(task_info.state, State::Terminated | State::Panicked) {
            drop(task_info);
            queue.remove_head();
            NUM_TASK_IN_QUEUE.fetch_sub(1, Ordering::Relaxed);
            continue;
        }

        if !pred(task.priority.value()) {
            return ConditionalNext::Rejected;
        }

        queue.remove_head();
        NUM_TASK_IN_QUEUE.fetch_sub(1, Ordering::Relaxed);

        start_running(&task, &mut task_info);

        drop(task_info);
        return ConditionalNext::Taken(task);
    }
}

/// Get a scheduler.
///
/// Takes `&SchedulerType` so the caller does not copy the full payload (the
/// embedded `CpuSet` makes `SchedulerType` large); only the discriminant is
/// matched.
pub(crate) fn get_scheduler(sched_type: &SchedulerType) -> &'static dyn Scheduler {
    match sched_type {
        #[cfg(feature = "sched_prioritized_fifo")]
        SchedulerType::PrioritizedFIFO(_) => &prioritized_fifo::SCHEDULER,
        #[cfg(feature = "sched_prioritized_rr")]
        SchedulerType::PrioritizedRR(_) => &prioritized_rr::SCHEDULER,
        #[cfg(feature = "sched_edf")]
        SchedulerType::EDF(_, _) => &edf::SCHEDULER,
        SchedulerType::DpWrap(_) => &dp_wrap::SCHEDULER,
        SchedulerType::ActiveVp(_, _) => &active_vp::SCHEDULER,
        SchedulerType::MixedVp(_, _, _) => &mixed_vp::SCHEDULER,
        SchedulerType::PassiveVp(_) => &passive_vp::SCHEDULER,
        #[cfg(feature = "sched_llft")]
        SchedulerType::LLFT(_, _) => &llft::SCHEDULER,
        #[cfg(feature = "sched_gedf")]
        SchedulerType::GEDF(_) => &gedf::SCHEDULER,
        SchedulerType::Panicked => &panicked::SCHEDULER,
    }
}

pub const fn get_priority(sched_type: &SchedulerType) -> u8 {
    let mut index = 0;
    while index < PRIORITY_LIST.len() {
        if PRIORITY_LIST[index].equals(sched_type) {
            return (PRIORITY_LIST.len() - 1 - index) as u8;
        }
        index += 1;
    }
    panic!("Scheduler type not registered in PRIORITY_LIST or equals()")
}

/// RAII wrapper representing one slot in `NUM_CLUSTERED_TASKS_IN_QUEUE`.
///
/// Constructing a `ClusteredTask` increments the counter. The counter is
/// decremented exactly once — either via [`take`] (explicit ownership
/// transfer) or via `Drop` (e.g. when a terminated task is discarded). If
/// `take` has already been called, `Drop` is a no-op.
///
/// [`take`]: ClusteredTask::take
pub(crate) struct ClusteredTask<T> {
    inner: Option<T>,
}

impl<T> ClusteredTask<T> {
    pub(crate) fn new(inner: T) -> Self {
        crate::task::NUM_CLUSTERED_TASKS_IN_QUEUE.fetch_add(1, Ordering::Relaxed);
        Self { inner: Some(inner) }
    }

    /// Take the inner value and decrement the counters.
    ///
    /// Returns `None` if the value has already been taken.
    /// After this call `Drop` will be a no-op.
    pub(crate) fn take(&mut self) -> Option<T> {
        let val = self.inner.take();
        if val.is_some() {
            crate::task::NUM_CLUSTERED_TASKS_IN_QUEUE.fetch_sub(1, Ordering::Relaxed);
        }
        val
    }
}

impl<T> Drop for ClusteredTask<T> {
    fn drop(&mut self) {
        // Decrement only if take() has not been called yet.
        if self.inner.is_some() {
            crate::task::NUM_CLUSTERED_TASKS_IN_QUEUE.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Maintain sleeping tasks by a delta list.
struct SleepingTasks {
    delta_list: DeltaList<Box<dyn FnOnce() + Send>>,
    base_time: Instant,
}

impl SleepingTasks {
    const fn new() -> Self {
        Self {
            delta_list: DeltaList::Nil,
            base_time: Instant::zero(),
        }
    }

    /// `dur` is a Duration.
    fn sleep_task(&mut self, handler: Box<dyn FnOnce() + Send>, mut dur: Duration) {
        if self.delta_list.is_empty() {
            self.base_time = Instant::now();
        } else {
            let diff = self.base_time.elapsed();
            dur += diff;
        }

        self.delta_list.insert(dur.as_nanos() as u64, handler);
    }

    /// Sleep until `next` (no relative duration).
    fn sleep_until_task(&mut self, handler: Box<dyn FnOnce() + Send>, next: Instant) {
        if self.delta_list.is_empty() {
            self.base_time = Instant::now();
        }
        let dur = next - self.base_time;

        self.delta_list.insert(dur.as_nanos() as u64, handler);
    }

    /// Wake tasks up.
    fn wake_task(&mut self) {
        while let Some((dur, _)) = self.delta_list.front() {
            let dur = Duration::from_nanos(dur);
            let elapsed = self.base_time.elapsed();

            if dur <= elapsed {
                // Timed out.
                if let DeltaList::Cons(data) = self.delta_list.pop().unwrap() {
                    let (_, handler, _) = data.into_inner();
                    handler(); // Invoke a handler.

                    self.base_time += dur;
                }
            } else {
                break;
            }
        }
    }

    /// Get the duration of between the current time and the time of the head.
    fn time_to_wait(&self) -> Option<Duration> {
        let (dur, _) = self.delta_list.front()?;
        let elapsed = self.base_time.elapsed().as_nanos() as u64;

        if elapsed >= dur {
            Some(Duration::from_nanos(0))
        } else {
            Some(Duration::from_nanos(dur - elapsed))
        }
    }
}

/// After `dur` time, `sleep_handler` will be invoked.
/// `dur` is microseconds.
pub(crate) fn sleep_task(sleep_handler: Box<dyn FnOnce() + Send>, dur: Duration) {
    {
        let mut node = MCSNode::new();
        let mut guard = SLEEPING.lock(&mut node);
        guard.sleep_task(sleep_handler, dur);
    }

    awkernel_lib::cpu::wake_cpu(0);
}

/// After reaching `next` time, `sleep_until_handler` will be invoked.
pub(crate) fn sleep_until_task(sleep_handler: Box<dyn FnOnce() + Send>, next: Instant) {
    {
        let mut node = MCSNode::new();
        let mut guard = SLEEPING.lock(&mut node);
        guard.sleep_until_task(sleep_handler, next);
    }

    awkernel_lib::cpu::wake_cpu(0);
}

/// Wake executable tasks up.
/// Waked tasks will be enqueued to their scheduler's queue.
///
/// This function should be called from only Awkernel.
/// So, do not call this from userland.
///
/// # Return Value
///
/// If there are sleeping tasks, this function returns the duration to wait.
/// If there are no sleeping tasks, this function returns `None`.
pub fn wake_task() -> Option<Duration> {
    // Check whether each running task exceeds the time quantum (RR) or its
    // active-VP budget (V-Fed) — see `active_vp`'s WCET contract for the
    // bound on this loop's per-cpu work.
    //
    // Only the RR quantum check preempts, so only it is skipped when
    // preemption is disabled. The active-VP budget accounting never sends
    // an IPI itself, and `get_next` gating relies on it either way, so it
    // runs on every call regardless of `PREEMPTION_ENABLED`.
    let mut quantum_wait: Option<Duration> = None;

    for cpu_id in 1..num_cpu() {
        if let Some(task_id) = get_current_task(cpu_id) {
            match get_scheduler_type_by_task_id(task_id) {
                #[cfg(feature = "sched_prioritized_rr")]
                Some(SchedulerType::PrioritizedRR(_)) => {
                    if PREEMPTION_ENABLED {
                        let wait =
                            prioritized_rr::SCHEDULER.invoke_preemption_tick(cpu_id, task_id);
                        quantum_wait = match (quantum_wait, wait) {
                            (Some(a), Some(b)) => Some(a.min(b)),
                            (a, b) => a.or(b),
                        };
                    }
                }
                Some(SchedulerType::ActiveVp(_, _)) => active_vp::tick_budget(cpu_id),
                // Only while running as this group's own active-VP work —
                // running here as a mere borrower of some *other* DAG's
                // passive-VP falls through to the `_` arm below, exactly
                // like a plain `PassiveVp` task already does, which is
                // correct: budget belongs to the core's true owner, not to
                // whoever it's currently lent to.
                Some(SchedulerType::MixedVp(active_set, _, _)) if active_set.contains(cpu_id) => {
                    active_vp::tick_budget(cpu_id)
                }
                _ => active_vp::mark_idle(cpu_id),
            }
        } else {
            active_vp::mark_idle(cpu_id);
        }
    }

    let mut node = MCSNode::new();
    let mut guard = SLEEPING.lock(&mut node);
    guard.wake_task();

    // A queued task may be waiting for a time quantum to expire. Nothing
    // else wakes the primary CPU at that time, so do not sleep beyond it.
    // If no task is queued, the next enqueue wakes the primary CPU.
    //
    // This is checked after `guard.wake_task()`: a sleep handler enqueues
    // its task on this CPU, and `wake_cpu(0)` does nothing here, so such a
    // task must be counted now.
    if NUM_TASK_IN_QUEUE.load(Ordering::Relaxed) == 0 {
        quantum_wait = None;
    }

    match (guard.time_to_wait(), quantum_wait) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priorities_follow_the_list() {
        for pair in PRIORITY_LIST.windows(2) {
            assert!(get_priority(&pair[0]) > get_priority(&pair[1]));
        }
        assert_eq!(get_priority(&SchedulerType::Panicked), 0);
    }

    #[cfg(all(
        feature = "sched_llft",
        feature = "sched_gedf",
        feature = "sched_prioritized_fifo"
    ))]
    #[test]
    fn gedf_is_between_llft_and_prioritized_fifo() {
        let gedf = SchedulerType::GEDF(10);
        assert!(gedf.equals(&SchedulerType::GEDF(20)));
        assert!(!gedf.is_clustered());
        assert!(get_priority(&SchedulerType::LLFT(0, CpuSet::empty())) > get_priority(&gedf));
        assert!(get_priority(&gedf) > get_priority(&SchedulerType::PrioritizedFIFO(0)));
    }

    #[cfg(feature = "sched_prioritized_fifo")]
    #[test]
    fn system_scheduler_is_prioritized_fifo_by_default() {
        let default = SchedulerType::PrioritizedFIFO(16);
        assert_eq!(system_scheduler(None, None, 16), default);
        assert_eq!(system_scheduler(Some(""), Some(""), 16), default);
        assert_eq!(
            system_scheduler(None, Some("31"), 16),
            SchedulerType::PrioritizedFIFO(31)
        );
    }

    #[test]
    fn main_task_has_the_highest_priority_by_default() {
        assert_eq!(DEFAULT_MAIN_PRIORITY, 31);
        assert_eq!(DEFAULT_SERVICE_PRIORITY, 16);
    }

    #[cfg(not(feature = "sched_prioritized_fifo"))]
    #[test]
    #[should_panic(expected = "is not enabled")]
    fn system_scheduler_must_be_set_without_prioritized_fifo() {
        system_scheduler(None, None, 16);
    }

    #[test]
    fn system_scheduler_is_selected_by_name() {
        #[cfg(feature = "sched_prioritized_rr")]
        assert_eq!(
            system_scheduler(Some("prioritized_rr"), Some("0"), 16),
            SchedulerType::PrioritizedRR(0)
        );
        #[cfg(feature = "sched_gedf")]
        assert_eq!(
            system_scheduler(Some("gedf"), None, 16),
            SchedulerType::GEDF(1_600_000)
        );
        #[cfg(feature = "sched_edf")]
        assert_eq!(
            system_scheduler(Some("edf"), Some("31"), 16),
            SchedulerType::EDF(100_000, CpuSet::all())
        );
        #[cfg(feature = "sched_llft")]
        assert_eq!(
            system_scheduler(Some("llft"), Some("0"), 16),
            SchedulerType::LLFT(3_200_000, CpuSet::all())
        );
    }

    #[test]
    #[should_panic(expected = "must be an enabled scheduler")]
    fn unknown_system_scheduler_is_rejected() {
        system_scheduler(Some("fifo"), None, 16);
    }

    #[test]
    #[should_panic(expected = "between 0 and 31")]
    fn system_priority_out_of_range_is_rejected() {
        system_scheduler(None, Some("32"), 16);
    }
}
