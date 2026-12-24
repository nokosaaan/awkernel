//! The DAG-pool / regular-pool worker CPU split.
//!
//! One worker core is carved out for regular (non-DAG) tasks — the shell,
//! driver services, and the like — so that a DAG-side scheduler (`EDF` over
//! [`global_dag_cpu_set`], or DAG-Fluid's `DpWrap`) is never delayed by
//! interference its admission math has no way to account for, and conversely
//! so that shell/service latency is never at the mercy of DAG-to-DAG
//! contention.
//!
//! The DAG pool can also be limited to the first CPUs at build time
//! ([`DAG_POOL_CPUS`]), e.g. to the P-cores of a hybrid processor. The CPUs
//! in neither pool then stay idle.
//!
//! This is pure CPU-id arithmetic: it holds no shared state and does not
//! depend on which admission policy (Federated or otherwise) is deciding
//! `SchedulerType`s. It used to live in `federated.rs`, but every DAG
//! scheduler needs it regardless of admission policy, and `scheduler.rs`
//! (dispatch) / `dp_wrap.rs`, `prioritized_fifo.rs`, `prioritized_rr.rs`
//! (preemption target filtering) all need to call it without depending on a
//! specific admission policy module.

use awkernel_lib::cpu::{core_kind, num_cpu, CoreKind, CpuSet};

/// Build-time limit of the DAG pool, `AWKERNEL_DAG_POOL_CPUS=<n>`: only CPUs
/// 1 to `n` run DAG-pool work. Unset: every worker but the regular-pool core.
/// CPU ids follow the APIC ids, which on Intel's hybrid processors number the
/// P-cores first; [`check_dag_pool`] verifies both.
const DAG_POOL_CPUS: Option<usize> = match option_env!("AWKERNEL_DAG_POOL_CPUS") {
    Some(value) => Some(parse_cpus(value)),
    None => None,
};

const fn parse_cpus(value: &str) -> usize {
    match usize::from_str_radix(value, 10) {
        Ok(cpus) if cpus > 0 => cpus,
        _ => panic!("AWKERNEL_DAG_POOL_CPUS must be a positive number of CPUs"),
    }
}

/// Whether the DAG pool / regular pool split (see [`is_dag_pool_core`] /
/// [`is_regular_pool_core`]) is in effect. Splitting off one core needs at
/// least 2 worker cores to leave anything for the DAG side, so systems with
/// only 1 worker (`num_cpu() < 3`) fall back to every worker being eligible
/// for both — i.e. today's shared-pool behavior, not a broken one.
pub(crate) fn dag_pool_split_active() -> bool {
    num_cpu() >= 3
}

/// True if `cpu_id` may run DAG-pool work.
///
/// The last worker core is carved out for regular (non-DAG) tasks — the
/// shell, driver services, and the like — so that a DAG's admission math
/// (e.g. Federated's `u = C/T`) is never invalidated by interference it has
/// no way to model, since none of that analysis accounts for shell/service
/// load. See [`super::get_next_task`] for where this gates dispatch, and
/// [`global_dag_cpu_set`] for the CPU set DAG nodes under `EDF` carry.
pub(crate) fn is_dag_pool_core(cpu_id: usize) -> bool {
    in_dag_pool(cpu_id, num_cpu(), DAG_POOL_CPUS)
}

/// [`is_dag_pool_core`] for `num_cpus` CPUs and the pool limit `limit`.
fn in_dag_pool(cpu_id: usize, num_cpus: usize, limit: Option<usize>) -> bool {
    if cpu_id == 0 || cpu_id >= num_cpus {
        return false;
    }
    // Too few CPUs to split (see `dag_pool_split_active`).
    if num_cpus < 3 {
        return true;
    }
    cpu_id != num_cpus - 1 && limit.is_none_or(|limit| cpu_id <= limit)
}

/// Log which CPUs the DAG pool has, and check it against the build-time limit
/// `AWKERNEL_DAG_POOL_CPUS`: the pool must have exactly that many CPUs, and no
/// E-cores among P-cores. Task sets are admitted for such a pool, so on an
/// error no DAG should run. Always `Ok` without a limit.
pub fn check_dag_pool() -> Result<(), &'static str> {
    let kinds = (1..num_cpu())
        .filter(|&cpu| is_dag_pool_core(cpu))
        .map(core_kind);
    let count = |kind| kinds.clone().filter(|&k| k == kind).count();
    let (performance, efficiency, unknown) = (
        count(Some(CoreKind::Performance)),
        count(Some(CoreKind::Efficiency)),
        count(None),
    );
    log::info!(
        "DAG pool: {} CPUs from CPU 1 ({performance} P-cores, {efficiency} E-cores, {unknown} of unknown kind), limit {DAG_POOL_CPUS:?}",
        performance + efficiency + unknown,
    );
    let Some(limit) = DAG_POOL_CPUS else {
        return Ok(());
    };
    if performance + efficiency + unknown != limit {
        return Err("the machine has fewer DAG-pool CPUs than AWKERNEL_DAG_POOL_CPUS");
    }
    if performance > 0 && efficiency > 0 {
        return Err("the DAG pool limited by AWKERNEL_DAG_POOL_CPUS has P-cores and E-cores");
    }
    Ok(())
}

/// True if `cpu_id` may run regular (non-DAG) work: the complement of
/// [`is_dag_pool_core`] among worker cores while the split is active, and
/// (like it) true everywhere while the split is inactive.
pub(crate) fn is_regular_pool_core(cpu_id: usize) -> bool {
    cpu_id != 0 && (!dag_pool_split_active() || cpu_id == num_cpu() - 1)
}

/// The CPU set for DAG nodes that run under global EDF over the DAG pool
/// (what the former GEDF scheduler did): every DAG-pool core
/// ([`is_dag_pool_core`]) not reserved by an exclusive cluster
/// (`task::is_cpu_reserved`, e.g. a Federated heavy DAG claimed at
/// admission). Read it when spawning the nodes, after admission has claimed
/// its clusters. If every DAG-pool core is reserved, falls back to the whole
/// DAG pool with a warning rather than handing out an empty set.
pub fn global_dag_cpu_set() -> CpuSet {
    let mut pool = CpuSet::empty();
    let mut free = CpuSet::empty();
    for cpu in (1..num_cpu()).filter(|&cpu| is_dag_pool_core(cpu)) {
        pool.insert(cpu);
        if !crate::task::is_cpu_reserved(cpu) {
            free.insert(cpu);
        }
    }
    if free.is_empty() {
        log::warn!(
            "global_dag_cpu_set: every DAG-pool core is reserved; using the whole DAG pool {pool:?}"
        );
        return pool;
    }
    free
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn test_dag_pool_split() {
        unsafe {
            awkernel_lib::cpu::set_num_cpu(10); // workers 1..10; last (9) is the regular-pool core
        }
        assert!(dag_pool_split_active());
        assert!(is_regular_pool_core(9));
        assert!(!is_dag_pool_core(9));
        for cpu in 1..9 {
            assert!(is_dag_pool_core(cpu), "cpu {cpu} should be in the DAG pool");
            assert!(
                !is_regular_pool_core(cpu),
                "cpu {cpu} should not be the regular-pool core"
            );
        }

        // Limited to 7 of 16 CPUs: 1..=7; the last CPU stays the regular one.
        let pool: Vec<usize> = (0..17).filter(|&c| in_dag_pool(c, 16, Some(7))).collect();
        assert_eq!(pool, (1..=7).collect::<Vec<_>>());
        // A limit beyond the machine never takes the regular-pool core.
        assert!(!in_dag_pool(9, 10, Some(20)));
        assert!(in_dag_pool(1, 2, Some(1)));

        // Too few workers to split: every worker is eligible for both pools
        // (today's shared-pool behavior), not eligible for neither.
        unsafe {
            awkernel_lib::cpu::set_num_cpu(2); // 1 worker only
        }
        assert!(!dag_pool_split_active());
        assert!(is_dag_pool_core(1));
        assert!(is_regular_pool_core(1));
    }
}
