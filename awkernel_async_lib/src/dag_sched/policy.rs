//! One module per DAG admission policy: an algorithm that turns
//! [`super::metrics::DagMetrics`] (and, where needed, [`super::graph::DagGraph`])
//! into an admission decision and a [`crate::scheduler::SchedulerType`] for a
//! DAG's nodes.

pub mod dag_fluid;
// Federated and V-Fed run DAGs on the `EDF` scheduler.
#[cfg(feature = "sched_edf")]
pub mod federated;
pub mod gedf;
pub mod sfs;
#[cfg(feature = "sched_edf")]
pub mod vfed;
