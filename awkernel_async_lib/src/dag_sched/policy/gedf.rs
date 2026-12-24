//! An offline schedulability test for global EDF, for comparison with the
//! admission tests of the other policies. The kernel does not use it: the
//! laxity baseline (global EDF over the DAG pool, with a priority among the
//! nodes of equal deadline) admits every DAG.

use crate::dag_sched::metrics::DagMetrics;

/// Whether global EDF meets every deadline of `tasks` on `m` cores by its
/// capacity augmentation bound `b = (3 + sqrt 5) / 2` (Li et al., "Analysis of
/// Federated and Global Scheduling for Parallel Real-Time Tasks", ECRTS 2014):
/// total utilization at most `m / b` and every critical path at most `T / b`.
/// The bound holds however EDF orders the nodes of one job.
///
/// The test is sufficient only: a rejected task set may well meet its
/// deadlines. `None` unless every deadline is implicit (`D = T`), which the
/// bound requires.
pub fn is_batch_feasible(tasks: &[DagMetrics], m: u16) -> Option<bool> {
    if tasks.iter().any(|t| t.relative_deadline != t.period) {
        return None;
    }
    // (3 + sqrt 5) / 2, rounded up.
    const BOUND: f64 = 2.618_034;
    let utilization: f64 = tasks
        .iter()
        .map(|t| t.volume as f64 / t.period as f64)
        .sum();
    Some(
        utilization * BOUND <= f64::from(m)
            && tasks
                .iter()
                .all(|t| t.critical_path as f64 * BOUND <= t.period as f64),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_augmentation_bound() {
        let dag = |c, l, t, d| DagMetrics::from_static(c, l, t, d);
        // U = 1.5 <= 4 / 2.618, L = 38 <= 100 / 2.618.
        assert_eq!(is_batch_feasible(&[dag(150, 38, 100, 100)], 4), Some(true));
        assert_eq!(is_batch_feasible(&[dag(150, 39, 100, 100)], 4), Some(false));
        assert_eq!(is_batch_feasible(&[dag(153, 38, 100, 100)], 4), Some(false));
        assert_eq!(is_batch_feasible(&[dag(150, 38, 100, 90)], 4), None);
    }
}
