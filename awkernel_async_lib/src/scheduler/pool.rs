//! The split of the worker CPUs into the DAG pool and the regular pool
//! (`dag_pool`).
//!
//! With `dag_pool`, the last worker CPU runs the tasks of the non-clustered
//! schedulers (the services, the shell, the logger, and other regular tasks),
//! and the other workers form the DAG pool, whose CPU set the DAG nodes use
//! ([`global_dag_cpu_set`]). Regular tasks then never run on, preempt, or
//! wake a CPU of the DAG pool, so they do not disturb the DAGs. On a 24-CPU
//! machine, CPU 0 is the primary CPU, CPU 23 the regular pool, and CPUs 1-22
//! the DAG pool (m = 22). Without it, the DAG nodes use every worker (CPUs
//! 1-23, m = 23) and the regular tasks run only where no clustered task does,
//! because the clustered schedulers come first in `PRIORITY_LIST`.
//!
//! The split needs at least two workers (`num_cpu() >= 3`). Without
//! `dag_pool`, or with fewer workers, every worker belongs to both pools.

use awkernel_lib::cpu::{num_cpu, CpuSet};

/// True if the worker CPUs are split into the two pools.
pub(crate) fn split_active() -> bool {
    cfg!(feature = "dag_pool") && num_cpu() >= 3
}

/// True if `cpu_id` belongs to the DAG pool.
pub(crate) fn is_dag_pool_core(cpu_id: usize) -> bool {
    cpu_id != 0 && cpu_id < num_cpu() && (!split_active() || cpu_id != num_cpu() - 1)
}

/// True if a task of a non-clustered scheduler may run on `cpu_id`, or
/// request a preemption on it. The primary CPU counts too, as without the
/// split: it never runs a task, so a preemption request never chooses it.
pub(crate) fn is_regular_candidate(cpu_id: usize) -> bool {
    !split_active() || cpu_id == 0 || cpu_id == num_cpu() - 1
}

/// The CPUs that a task of a non-clustered scheduler may request a
/// preemption on.
pub(crate) fn regular_cpus() -> impl Iterator<Item = usize> {
    (0..num_cpu()).filter(|&cpu_id| is_regular_candidate(cpu_id))
}

/// The CPU set of the DAG pool, for the DAG nodes of a global scheduler
/// (`SchedulerType::EDF(deadline, global_dag_cpu_set())`).
pub fn global_dag_cpu_set() -> CpuSet {
    let mut pool = CpuSet::empty();
    for cpu_id in (1..num_cpu()).filter(|&cpu_id| is_dag_pool_core(cpu_id)) {
        pool.insert(cpu_id);
    }
    pool
}

#[cfg(all(test, feature = "dag_pool"))]
mod tests {
    use super::*;

    #[test]
    fn test_dag_pool_split() {
        unsafe {
            awkernel_lib::cpu::set_num_cpu(10); // workers 1..10; the last (9) is the regular pool
        }
        assert!(split_active());
        assert!(is_regular_candidate(9));
        assert!(!is_dag_pool_core(9));
        for cpu in 1..9 {
            assert!(is_dag_pool_core(cpu), "cpu {cpu} should be in the DAG pool");
            assert!(
                !is_regular_candidate(cpu),
                "cpu {cpu} is not the regular pool"
            );
        }
        assert_eq!(
            global_dag_cpu_set().iter().collect::<alloc::vec::Vec<_>>(),
            (1..9).collect::<alloc::vec::Vec<_>>()
        );

        unsafe {
            awkernel_lib::cpu::set_num_cpu(2); // 1 worker only
        }
        assert!(!split_active());
        assert!(is_dag_pool_core(1));
        assert!(is_regular_candidate(1));
    }
}
