//! DAG-Fluid admission and job templates, shared by the kernel-side build
//! (`build_dag.rs`) and the host-side offline switch table generation
//! (`build.rs`, which includes this file with `#[path]`), so both decide
//! exactly the same: which DAGs are admitted, and with which segments.
//!
//! This file must compile in both crates: it only uses `alloc`, the YAML
//! model (`parse_yaml`), `dag_stats`, and `awkernel_async_lib`'s pure
//! DAG-Fluid functions. Each crate uses only part of it (the kernel build
//! never calls [`plan_offline`], and non-DAG-Fluid builds only
//! [`dag_graph`]), hence the module-wide `dead_code` allowance.
#![allow(dead_code)]

use crate::{
    dag_stats::compute_dag_stats,
    parse_yaml::{DagData, NodeData},
};
use alloc::{string::String, vec, vec::Vec};
use awkernel_async_lib::dag_sched::{
    fluid_table::{self, BuiltTable, Layout, OfflineDag, TableError},
    graph::DagGraph,
    job_table::SegmentTemplate,
    metrics::DagMetrics,
    policy::dag_fluid,
    precondition::{self, Policy},
    resource::UTILIZATION_SCALE,
};
use core::{borrow::Borrow, time::Duration};

/// `dag_data`'s node ids in ascending order: [`DagGraph`] index `v` of
/// [`dag_graph`]'s output is node `sorted_node_ids(dag_data)[v]`.
pub(crate) fn sorted_node_ids(dag_data: &DagData) -> Vec<u32> {
    let mut ids: Vec<u32> = dag_data.get_nodes().iter().map(|n| n.get_id()).collect();
    ids.sort_unstable();
    ids
}

/// One DAG's [`DagGraph`]: nodes in ascending node-id order (see
/// [`sorted_node_ids`]; also the list-scheduling priority list), WCET =
/// `execution_time`, one edge per `out_links` entry.
pub(crate) fn dag_graph(dag_data: &DagData) -> Result<DagGraph, String> {
    let ids = sorted_node_ids(dag_data);
    let index_of = |id: u32| ids.binary_search(&id).ok();

    let mut wcet = vec![0u64; ids.len()];
    let mut edges = Vec::new();
    for node in dag_data.get_nodes() {
        let from = index_of(node.get_id()).ok_or_else(|| String::from("duplicate node id"))?;
        wcet[from] = node.get_execution_time();
        for &to_id in node.get_out_links() {
            let to =
                index_of(to_id).ok_or_else(|| alloc::format!("link to unknown node id {to_id}"))?;
            edges.push((from, to));
        }
    }
    DagGraph::new(wcet, &edges).ok_or_else(|| String::from("DAG edge out of range"))
}

/// Why a DAG cannot be turned into a DAG-Fluid job template.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FluidDagError {
    /// No source period or no sink deadline.
    MissingTiming,
    Graph(String),
    /// The admission test has no answer (degenerate decomposition).
    Infeasible,
    /// A time does not convert to a `Duration`.
    InvalidDuration,
}

/// The run-time costs a DAG-Fluid plan leaves room for. The papers assume
/// none; with all three zero (the default) admission and plan are exactly
/// theirs. `build.rs` reads them from `RD_GEN_FLUID_EDGE_US`,
/// `RD_GEN_FLUID_NODE_US` and `RD_GEN_FLUID_SLOT_US`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Overhead {
    /// From a node's end until its successors are ready (communication and
    /// wake-up). Only `τ_paral`: in a `τ_seq` one CPU runs the nodes one
    /// after another, so this time is part of the hand-over in `node`.
    pub(crate) edge: Duration,
    /// Per node and job: CPU time beyond its execution time, and handing the
    /// CPU over to it.
    pub(crate) node: Duration,
    /// Per slot: from its scheduled start until its node runs.
    pub(crate) slot: Duration,
}

impl Overhead {
    pub(crate) const ZERO: Self = Self {
        edge: Duration::ZERO,
        node: Duration::ZERO,
        slot: Duration::ZERO,
    };
}

/// How many slot starts ([`Overhead::slot`]) one DAG's plan is charged for,
/// and how early it ends. The number of slots depends on the finished table,
/// which depends on the charge, so [`plan_offline`] determines it, and the
/// kernel is given the result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SlotCharge<'a> {
    /// Plan the DAG as `τ_paral` even if `C <= D*` (it was when its slots
    /// were counted).
    pub(crate) parallel: bool,
    /// Slots per thread of each segment, in one job (missing: 0).
    pub(crate) per_segment: &'a [u32],
    /// Plan the DAG for a relative deadline this much before its own (see
    /// [`Options::max_slack`]).
    pub(crate) slack: Duration,
}

/// One DAG prepared for DAG-Fluid: its required capacity and its job
/// template (the segments the planner lays out).
#[derive(Debug, Clone)]
pub(crate) struct FluidDag {
    pub(crate) metrics: DagMetrics,
    pub(crate) required: f64,
    pub(crate) period: Duration,
    pub(crate) virtual_deadline: Duration,
    pub(crate) segments: Vec<SegmentTemplate>,
    /// `τ_seq` (`C <= D*`): the whole DAG as one sequential thread of rate
    /// `C/D*`, one segment without a node list. Otherwise `τ_paral`.
    pub(crate) is_seq: bool,
}

/// Prepare `dag_data` for DAG-Fluid. `unit` converts a value in the YAML's
/// time unit (possibly fractional) to a `Duration`.
///
/// - `τ_paral` (`C > D*`): the segments of Algorithm 1 (deadlines, rates,
///   release offsets), with each segment's completion gate and active nodes
///   as node ids.
/// - `τ_seq` (`C <= D*`): one segment `[0, D*)` of rate `C/D*` and one
///   thread, without a node list (any node of the job may run in its slot),
///   gated by the sink(s). TC 2020/2022 Sect. 8 put it into DP-Wrap like any
///   other thread.
///
/// `overhead` and `charge` make the plan's slots longer than the work:
/// every WCET grows by `overhead.node`, a successor starts `overhead.edge`
/// after its predecessors (`τ_paral`), and every thread of a segment grows by
/// `overhead.slot` per slot it is charged for. `C`, `L` and the class follow
/// from the grown values, and `D*` from the deadline less `charge.slack`. The
/// returned `metrics` are the DAG's own.
pub(crate) fn fluid_dag(
    dag_data: &DagData,
    unit: impl Fn(f64) -> Option<Duration>,
    overhead: &Overhead,
    charge: SlotCharge<'_>,
) -> Result<FluidDag, FluidDagError> {
    let stats = compute_dag_stats(dag_data);
    let period = dag_data
        .get_nodes()
        .iter()
        .find(|node| node.is_source())
        .and_then(NodeData::get_period)
        .ok_or(FluidDagError::MissingTiming)?;
    let relative_deadline = dag_data
        .get_nodes()
        .iter()
        .find(|node| node.is_sink())
        .and_then(NodeData::get_end_to_end_deadline)
        .ok_or(FluidDagError::MissingTiming)?;
    let metrics =
        DagMetrics::from_static(stats.volume, stats.critical_path, period, relative_deadline);

    // Overheads and slack are far below the YAML's time unit: compute in
    // nanoseconds then, and in the unit itself (as without them) otherwise.
    let nanos =
        |d: Duration| u64::try_from(d.as_nanos()).map_err(|_| FluidDagError::InvalidDuration);
    let scale = if *overhead == Overhead::ZERO && charge.slack.is_zero() {
        1
    } else {
        nanos(unit(1.0).ok_or(FluidDagError::InvalidDuration)?)?
    };
    let scaled = |v: u64| v.checked_mul(scale).ok_or(FluidDagError::InvalidDuration);
    let to_duration = |v: f64| unit(v / scale as f64).ok_or(FluidDagError::InvalidDuration);
    let (edge, node, slot) = (
        nanos(overhead.edge)?,
        nanos(overhead.node)?,
        nanos(overhead.slot)?,
    );
    // The same bound for every sum below: overheads a build asks for are not
    // near it, but they come from outside.
    let slot_cost = |segment: usize| {
        let slots = charge.per_segment.get(segment).copied().unwrap_or(0);
        u64::from(slots)
            .checked_mul(slot)
            .ok_or(FluidDagError::InvalidDuration)
    };

    let plain = dag_graph(dag_data).map_err(FluidDagError::Graph)?;
    let mut volume: u64 = 0;
    let graph = plain
        .map_wcet(|wcet| {
            let grown = scaled(wcet).ok()?.checked_add(node)?;
            volume = volume.checked_add(grown)?;
            Some(grown)
        })
        .ok_or(FluidDagError::InvalidDuration)?;
    let period_scaled = scaled(period)?;
    let deadline_scaled = scaled(relative_deadline)?
        .checked_sub(nanos(charge.slack)?)
        .filter(|&deadline| deadline > 0)
        .ok_or(FluidDagError::Infeasible)?;
    let node_ids = sorted_node_ids(dag_data);

    // `D*` depends on `L` only for arbitrary deadlines (Table 1).
    let seq_path: u64 = dag_fluid::decompose_segments(&graph)
        .iter()
        .map(|segment| segment.duration)
        .sum();
    let d_star = dag_fluid::virtual_deadline(period_scaled, deadline_scaled, seq_path);
    let seq_volume = volume
        .checked_add(slot_cost(0)?)
        .ok_or(FluidDagError::InvalidDuration)?;

    let (required, d_star, templates, is_seq) = if charge.parallel || seq_volume > d_star {
        let graph = graph.with_edge_delay(edge);
        let mut segments = dag_fluid::decompose_segments(&graph);
        let gaps = dag_fluid::segment_gaps(&graph);
        let mut critical_path: u64 = gaps.iter().sum();
        // Slots counted for a `τ_seq` say nothing about these segments.
        for (j, segment) in segments.iter_mut().enumerate() {
            if charge.parallel {
                let cost = slot_cost(j)?;
                segment.duration = segment
                    .duration
                    .checked_add(cost)
                    .ok_or(FluidDagError::InvalidDuration)?;
                volume = cost
                    .checked_mul(u64::from(segment.concurrency))
                    .and_then(|cost| volume.checked_add(cost))
                    .ok_or(FluidDagError::InvalidDuration)?;
            }
            critical_path = critical_path
                .checked_add(segment.duration)
                .ok_or(FluidDagError::InvalidDuration)?;
        }
        if critical_path > deadline_scaled {
            return Err(FluidDagError::Infeasible);
        }
        let d_star = dag_fluid::virtual_deadline(period_scaled, deadline_scaled, critical_path);
        let gap_total: u64 = gaps.iter().sum();
        let required =
            dag_fluid::parallel_capacity(volume, period_scaled, d_star, gap_total, &segments)
                .ok_or(FluidDagError::Infeasible)?;
        let schedule = d_star
            .checked_sub(gap_total)
            .and_then(|d| dag_fluid::assign_segment_deadlines(&segments, volume, d))
            .ok_or(FluidDagError::Infeasible)?;
        // Where each segment ends without the gaps: exactly where the next
        // one starts, so that the rounded times agree too. A segment that
        // ended 1 ns into the next one would be a DP of its own.
        let ends = dag_fluid::segment_release_offsets(&schedule)
            .into_iter()
            .skip(1)
            .chain([(d_star - gap_total) as f64]);
        // Gates and active nodes come back as graph indices; templates keep
        // node ids.
        let to_ids = |nodes: Vec<usize>| -> Vec<u32> {
            nodes
                .iter()
                .filter_map(|&v| node_ids.get(v).copied())
                .collect()
        };
        let gates = dag_fluid::segment_completion_gates(&graph);
        let active = dag_fluid::segment_active_nodes(&graph);
        let mut templates = Vec::with_capacity(schedule.len());
        let mut passed_gaps: u64 = 0;
        let mut start = 0.0;
        for ((((seg, end), gap), gate), nodes) in
            schedule.iter().zip(ends).zip(gaps).zip(gates).zip(active)
        {
            passed_gaps += gap; // at most `critical_path`
            let offset = to_duration(start + passed_gaps as f64)?;
            let segment_end = to_duration(end + passed_gaps as f64)?;
            start = end;
            templates.push(SegmentTemplate {
                offset,
                relative_deadline: segment_end.saturating_sub(offset),
                concurrency: seg.concurrency,
                rate: seg.rate,
                gate_nodes: to_ids(gate),
                active_nodes: to_ids(nodes),
            });
        }
        (required, d_star, templates, false)
    } else {
        let sinks: Vec<u32> = dag_data
            .get_nodes()
            .iter()
            .filter(|node| node.is_sink())
            .map(NodeData::get_id)
            .collect();
        let rate = seq_volume as f64 / d_star as f64;
        let template = SegmentTemplate {
            offset: Duration::ZERO,
            relative_deadline: to_duration(d_star as f64)?,
            concurrency: 1,
            rate,
            gate_nodes: sinks,
            active_nodes: Vec::new(),
        };
        let required = dag_fluid::concurrent_jobs(d_star, period_scaled) * rate;
        (required, d_star, alloc::vec![template], true)
    };

    Ok(FluidDag {
        metrics,
        required,
        period: to_duration(period_scaled as f64)?,
        virtual_deadline: to_duration(d_star as f64)?,
        segments: templates,
        is_seq,
    })
}

/// [`UTILIZATION_SCALE`]-scaled capacity a DAG reserves, exactly as
/// `resource::reserve_dagfluid_capacity` computes it.
pub(crate) fn scaled_capacity(required: f64) -> u64 {
    (required.max(0.0) * UTILIZATION_SCALE as f64) as u64
}

/// One DAG [`admit_offline`] admitted.
struct AdmittedDag {
    is_seq: bool,
    offline: OfflineDag,
}

/// The offline counterpart of `build_dag`'s DAG-Fluid admission: admit
/// `dags` in order against `pool_cpus` shared cores, with the same
/// precondition, capacity test and rounding as the kernel. The task set is
/// admitted as a whole: the first DAG that is not rejects it. `charges` is
/// indexed like `dags`.
fn admit_offline(
    dags: &[impl Borrow<DagData>],
    pool_cpus: usize,
    unit: impl Fn(f64) -> Option<Duration> + Copy,
    overhead: &Overhead,
    charges: &[OwnedCharge],
) -> Result<Vec<AdmittedDag>, PlanError> {
    let capacity = (pool_cpus as u64).saturating_mul(UTILIZATION_SCALE);
    let mut committed: u64 = 0;
    let mut admitted = Vec::with_capacity(dags.len());
    for (index, dag_data) in dags.iter().enumerate() {
        let rejected = PlanError::NotAdmitted { dag: index };
        let charge = charges.get(index).map(OwnedCharge::get).unwrap_or_default();
        let Ok(dag) = fluid_dag(dag_data.borrow(), unit, overhead, charge) else {
            return Err(rejected);
        };
        if precondition::check(Policy::DagFluid, index as u32, &dag.metrics).is_err() {
            return Err(rejected);
        }
        committed = committed.saturating_add(scaled_capacity(dag.required));
        if committed > capacity {
            return Err(rejected);
        }
        admitted.push(AdmittedDag {
            is_seq: dag.is_seq,
            offline: OfflineDag {
                period: dag.period,
                virtual_deadline: dag.virtual_deadline,
                segments: dag.segments,
            },
        });
    }
    Ok(admitted)
}

/// A [`SlotCharge`] that owns its counts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct OwnedCharge {
    pub(crate) parallel: bool,
    pub(crate) per_segment: Vec<u32>,
    pub(crate) slack: Duration,
}

impl OwnedCharge {
    pub(crate) fn get(&self) -> SlotCharge<'_> {
        SlotCharge {
            parallel: self.parallel,
            per_segment: &self.per_segment,
            slack: self.slack,
        }
    }

    /// Raise the charge to at least `counted`, the slots of a plan made with
    /// it. Returns whether it had been too low.
    fn raise(&mut self, is_seq: bool, counted: &[u32]) -> bool {
        if self.parallel == is_seq {
            // Until now charged as a `τ_seq` (`parallel` never goes back).
            *self = Self {
                parallel: true,
                per_segment: Vec::new(),
                slack: self.slack,
            };
        }
        self.per_segment
            .resize(self.per_segment.len().max(counted.len()), 0);
        let mut raised = false;
        for (charged, &counted) in self.per_segment.iter_mut().zip(counted) {
            if *charged < counted {
                *charged = counted;
                raised = true;
            }
        }
        raised
    }
}

/// CPUs that run only `dags` (task set indices, ascending).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Cluster {
    pub(crate) cpus: usize,
    pub(crate) dags: Vec<usize>,
}

/// A whole task set planned offline ([`plan_offline`]).
pub(crate) struct OfflinePlan {
    /// What each DAG of the task set was charged; the kernel must prepare
    /// the DAGs with the same.
    pub(crate) charges: Vec<OwnedCharge>,
    pub(crate) table: BuiltTable,
    /// How many tables were built (the most for one DAG with clusters).
    pub(crate) rounds: usize,
    /// The clusters in pool order; empty if all DAGs share the pool.
    pub(crate) clusters: Vec<Cluster>,
}

/// Why [`plan_offline`] has no plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PlanError {
    /// `dag` (task set index) does not fit next to the ones before it, or
    /// cannot run under DAG-Fluid at all. No DAG of the task set runs then.
    NotAdmitted {
        dag: usize,
    },
    Table(TableError),
    /// More slots than charged in every one of [`MAX_PLAN_ROUNDS`] tables.
    SlotsNotSettled,
}

/// Most tables [`plan_offline`] builds for one task set.
const MAX_PLAN_ROUNDS: usize = 200;

/// Admit `dags` against `pool_cpus` shared cores and build their switch
/// table in `layout`, leaving room for `overhead`.
///
/// The slots each segment gets are only known from the table, and charging
/// for them ([`Overhead::slot`]) changes the table. So: build one, count its
/// slots, raise the charges that were too low, and repeat until a table has
/// no more slots than were charged. Charges only go up, so the last table's
/// are enough whatever the way there, or the task set is rejected.
pub(crate) fn plan_offline(
    dags: &[DagData],
    pool_cpus: usize,
    per_node: bool,
    unit: impl Fn(f64) -> Option<Duration> + Copy,
    overhead: &Overhead,
    layout: Layout,
) -> Result<OfflinePlan, PlanError> {
    let charges = vec![OwnedCharge::default(); dags.len()];
    plan_from(charges, dags, pool_cpus, per_node, unit, overhead, layout)
}

/// [`plan_offline`], starting from `charges` (one per DAG).
fn plan_from(
    mut charges: Vec<OwnedCharge>,
    dags: &[impl Borrow<DagData>],
    pool_cpus: usize,
    per_node: bool,
    unit: impl Fn(f64) -> Option<Duration> + Copy,
    overhead: &Overhead,
    layout: Layout,
) -> Result<OfflinePlan, PlanError> {
    for rounds in 1..=MAX_PLAN_ROUNDS {
        let (is_seq, offline): (Vec<bool>, Vec<OfflineDag>) =
            admit_offline(dags, pool_cpus, unit, overhead, &charges)?
                .into_iter()
                .map(|dag| (dag.is_seq, dag.offline))
                .unzip();
        let table = fluid_table::build_with(&offline, pool_cpus, per_node, layout)
            .map_err(PlanError::Table)?;

        let mut raised = false;
        if !overhead.slot.is_zero() {
            let slots = table.slots_per_segment(&offline);
            for ((charge, is_seq), counted) in charges.iter_mut().zip(is_seq).zip(&slots) {
                raised |= charge.raise(is_seq, counted);
            }
        }
        if !raised {
            return Ok(OfflinePlan {
                charges,
                table,
                rounds,
                clusters: Vec::new(),
            });
        }
    }
    Err(PlanError::SlotsNotSettled)
}

/// Which DAGs share CPUs (`RD_GEN_FLUID_CLUSTERS`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Clusters {
    /// All of them share the pool.
    #[default]
    None,
    /// Each has CPUs of its own.
    PerDag,
    /// As `PerDag` where that fits into the pool; otherwise some share a
    /// cluster.
    Grouped,
}

/// How [`plan_clusters`] plans a task set. The default is [`plan_offline`]
/// with [`Layout::Wrap`] and slots per DAG.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Options {
    pub(crate) per_node: bool,
    pub(crate) layout: Layout,
    pub(crate) clusters: Clusters,
    /// Plan each DAG to finish up to this much before its deadline, as far as
    /// the CPUs it runs on allow (`RD_GEN_FLUID_SLACK_US`). No task set is
    /// rejected for it, and no cluster grows. The deadline itself, which
    /// decides whether a job missed, stays.
    pub(crate) max_slack: Duration,
}

/// Most DAGs [`Clusters::Grouped`] looks for groups in: it plans every subset
/// of them. Larger task sets are planned as with [`Clusters::PerDag`].
const MAX_GROUPED_DAGS: usize = 10;

/// [`plan_offline`] on clusters of CPUs: each has the fewest CPUs on which
/// [`plan_offline`] accepts its DAGs. If the clusters do not fit into
/// `pool_cpus` together, all DAGs share the pool as without clusters, so no
/// task set is lost.
///
/// Inside its cluster a DAG runs as DAG-Fluid does on that many CPUs, with
/// the same guarantee, and clusters share no CPU. Only the segment boundaries
/// of the DAGs in the cluster cut its DPs, which is what saves the switches;
/// the price is the capacity lost to rounding, less than one CPU per cluster.
pub(crate) fn plan_clusters(
    dags: &[DagData],
    pool_cpus: usize,
    unit: impl Fn(f64) -> Option<Duration> + Copy,
    overhead: &Overhead,
    options: &Options,
) -> Result<OfflinePlan, PlanError> {
    let Options {
        per_node, layout, ..
    } = *options;
    // The plan of `members` alone on `cpus` CPUs.
    let plan = |members: &[&DagData], charges: Vec<OwnedCharge>, cpus: usize| {
        plan_from(charges, members, cpus, per_node, unit, overhead, layout).ok()
    };
    let tightened = |members: &[&DagData], loose: OfflinePlan| {
        let cpus = loose.table.cpus;
        with_slack(loose, members.len(), options.max_slack, |charges| {
            plan(members, charges, cpus)
        })
    };
    let all: Vec<&DagData> = dags.iter().collect();
    let shared = || {
        plan_offline(dags, pool_cpus, per_node, unit, overhead, layout)
            .map(|loose| tightened(&all, loose))
    };
    let fewest = |members: &[&DagData], cpus: core::ops::RangeInclusive<usize>| {
        cpus.into_iter()
            .find_map(|cpus| plan(members, vec![OwnedCharge::default(); members.len()], cpus))
    };

    if options.clusters == Clusters::None {
        return shared();
    }
    let mut parts: Vec<(Vec<usize>, OfflinePlan)> = Vec::with_capacity(dags.len());
    for (index, &dag) in all.iter().enumerate() {
        let Some(own) = fewest(&[dag], 1..=pool_cpus) else {
            return shared();
        };
        parts.push((vec![index], own));
    }
    let needed: usize = parts.iter().map(|(_, own)| own.table.cpus).sum();
    if needed > pool_cpus && options.clusters == Clusters::Grouped && dags.len() <= MAX_GROUPED_DAGS
    {
        let alone: Vec<usize> = parts.iter().map(|(_, own)| own.table.cpus).collect();
        // By subset (bit `i`: DAG `i`): its plan, if it saves a CPU over its
        // DAGs apart. Otherwise it is no use as a group.
        let mut subsets: Vec<Option<(Vec<usize>, OfflinePlan)>> =
            (0..1usize << dags.len()).map(|_| None).collect();
        for (index, own) in parts.into_iter().enumerate() {
            subsets[1 << index] = Some(own);
        }
        for (subset, best) in subsets.iter_mut().enumerate().skip(1) {
            if best.is_some() {
                continue;
            }
            let indices: Vec<usize> = (0..dags.len()).filter(|i| subset >> i & 1 == 1).collect();
            let members: Vec<&DagData> = indices.iter().map(|&i| all[i]).collect();
            let apart: usize = indices.iter().map(|&i| alone[i]).sum();
            let most = (apart - 1).min(pool_cpus);
            *best = fewest(&members, 1..=most).map(|plan| (indices, plan));
        }
        let cpus: Vec<Option<usize>> = subsets
            .iter()
            .map(|plan| plan.as_ref().map(|(_, plan)| plan.table.cpus))
            .collect();
        let Some(chosen) = best_partition(&cpus, pool_cpus) else {
            return shared();
        };
        parts = chosen
            .into_iter()
            .filter_map(|subset| subsets[subset].take())
            .collect();
    } else if needed > pool_cpus {
        return shared();
    }

    let mut charges = vec![OwnedCharge::default(); dags.len()];
    let mut order = Vec::with_capacity(dags.len());
    let mut tables = Vec::with_capacity(parts.len());
    let mut clusters = Vec::with_capacity(parts.len());
    let mut rounds = 0;
    for (indices, loose) in parts {
        let members: Vec<&DagData> = indices.iter().map(|&i| all[i]).collect();
        let part = tightened(&members, loose);
        rounds = rounds.max(part.rounds);
        for (&index, charge) in indices.iter().zip(part.charges) {
            charges[index] = charge;
        }
        order.extend_from_slice(&indices);
        clusters.push(Cluster {
            cpus: part.table.cpus,
            dags: indices,
        });
        tables.push(part.table);
    }
    // The kernel numbers the DAGs in the order of the task set.
    match fluid_table::join(&tables, pool_cpus).and_then(|table| table.renumber(&order)) {
        Ok(table) => Ok(OfflinePlan {
            charges,
            table,
            rounds,
            clusters,
        }),
        Err(_) => shared(),
    }
}

/// Split the task set into subsets that need at most `pool_cpus` CPUs
/// together: as many as possible, so that few DAGs cut each other's DPs, and
/// of those with the fewest CPUs. `cpus` is indexed by subset (bit `i`: DAG
/// `i`); `None`: not to be used.
fn best_partition(cpus: &[Option<usize>], pool_cpus: usize) -> Option<Vec<usize>> {
    struct Search<'a> {
        cpus: &'a [Option<usize>],
        chosen: Vec<usize>,
        best: Option<(usize, Vec<usize>)>,
    }
    impl Search<'_> {
        fn run(&mut self, rest: usize, left: usize) {
            if rest == 0 {
                let better = self.best.as_ref().is_none_or(|(best_left, best)| {
                    (self.chosen.len(), left) > (best.len(), *best_left)
                });
                if better {
                    self.best = Some((left, self.chosen.clone()));
                }
                return;
            }
            // Each split once: the subset with the lowest DAG comes next.
            let lowest = 1 << rest.trailing_zeros();
            let others = rest ^ lowest;
            let mut more = others;
            loop {
                let subset = lowest | more;
                if let Some(left) = self.cpus[subset].and_then(|cpus| left.checked_sub(cpus)) {
                    self.chosen.push(subset);
                    self.run(rest ^ subset, left);
                    self.chosen.pop();
                }
                if more == 0 {
                    break;
                }
                more = (more - 1) & others;
            }
        }
    }
    let mut search = Search {
        cpus,
        chosen: Vec::new(),
        best: None,
    };
    search.run(cpus.len().checked_sub(1)?, pool_cpus);
    search.best.map(|(_, chosen)| chosen)
}

/// The plan of `loose`'s DAGs that ends each of them up to `max` before its
/// deadline: first all by the same time, as long as `plan` has a plan for
/// it, then each in turn by what is left. (Delays are times, not shares of a
/// deadline; hence the same time and not the same ratio.) To the microsecond.
///
/// A plan is only taken if `plan` made it, so it holds like any other. More
/// slack does not always need more CPUs, so there may be a plan with more.
fn with_slack(
    loose: OfflinePlan,
    dags: usize,
    max: Duration,
    plan: impl Fn(Vec<OwnedCharge>) -> Option<OfflinePlan>,
) -> OfflinePlan {
    let max = u64::try_from(max.as_micros())
        .unwrap_or(u64::MAX)
        .min(MAX_SLACK_US);
    let mut slack = vec![0u64; dags];
    let mut best = loose;
    // Raise the slack of `who` together.
    let mut raise = |who: core::ops::Range<usize>| {
        let (mut enough, mut too_much) = (slack[who.start], max + 1);
        let mut next = max;
        while enough < next && next < too_much {
            let mut tried = slack.clone();
            tried[who.clone()].fill(next);
            let charges = tried
                .iter()
                .map(|&us| OwnedCharge {
                    slack: Duration::from_micros(us),
                    ..OwnedCharge::default()
                })
                .collect();
            match plan(charges) {
                Some(plan) => {
                    best = plan;
                    slack = tried;
                    enough = next;
                }
                None => too_much = next,
            }
            next = enough + (too_much - enough) / 2;
        }
    };
    raise(0..dags);
    if dags > 1 {
        for dag in 0..dags {
            raise(dag..dag + 1);
        }
    }
    best
}

/// The most slack [`with_slack`] tries: longer than any deadline here.
const MAX_SLACK_US: u64 = 60_000_000;

#[cfg(test)]
mod tests {
    use super::*;
    use awkernel_async_lib::scheduler::dp_wrap::switch_table::ANY_NODE;

    fn ms(v: f64) -> Option<Duration> {
        Duration::try_from_secs_f64(v / 1e3).ok()
    }

    fn us(v: u64) -> Duration {
        Duration::from_micros(v)
    }

    /// `wcet[i]` is node `i`'s; implicit deadline `period`.
    fn dag(wcet: &[u64], edges: &[(u32, u32)], period: u64) -> DagData {
        let last = wcet.len() - 1;
        let mut yaml = String::from("links:\n");
        for (from, to) in edges {
            yaml.push_str(&alloc::format!("  - source: {from}\n    target: {to}\n"));
        }
        yaml.push_str("nodes:\n");
        for (id, wcet) in wcet.iter().enumerate() {
            yaml.push_str(&alloc::format!(
                "  - execution_time: {wcet}\n    id: {id}\n"
            ));
            if id == 0 {
                yaml.push_str(&alloc::format!("    period: {period}\n"));
            }
            if id == last {
                yaml.push_str(&alloc::format!("    end_to_end_deadline: {period}\n"));
            }
        }
        crate::parse_yaml::parse_dags(&[yaml.as_str()])
            .unwrap()
            .remove(0)
    }

    /// 0 -> {1, 2} -> 3.
    fn diamond(wcet: [u64; 4], period: u64) -> DagData {
        dag(&wcet, &[(0, 1), (0, 2), (1, 3), (2, 3)], period)
    }

    fn prepare(dag: &DagData, overhead: Overhead) -> FluidDag {
        fluid_dag(dag, ms, &overhead, SlotCharge::default()).unwrap()
    }

    #[test]
    fn a_sequential_dag_grows_by_nodes_and_slots_but_not_edges() {
        let dag = diamond([5, 10, 10, 5], 100);
        assert_eq!(prepare(&dag, Overhead::ZERO).required, 0.3);
        let overhead = Overhead {
            edge: us(9_000),
            node: us(500),
            slot: us(250),
        };
        let charge = SlotCharge {
            parallel: false,
            per_segment: &[4],
            ..SlotCharge::default()
        };
        let grown = fluid_dag(&dag, ms, &overhead, charge).unwrap();
        assert!(grown.is_seq);
        // 30 + 4 nodes * 0.5 + 4 slots * 0.25 = 33 of 100 ms.
        assert!((grown.required - 0.33).abs() < 1e-12);
        assert!((grown.segments[0].rate - 0.33).abs() < 1e-12);
        assert_eq!(grown.virtual_deadline, Duration::from_millis(100));
    }

    /// C = 90 > D = 50. With an edge delay the plan has a gap after node 0
    /// and one before node 3, and the rest of `D*` carries the same work.
    #[test]
    fn a_parallel_dag_waits_out_every_edge() {
        let dag = diamond([5, 40, 40, 5], 60);
        let overhead = Overhead {
            edge: us(1_000),
            ..Overhead::ZERO
        };
        let plain = prepare(&dag, Overhead::ZERO);
        let grown = prepare(&dag, overhead);
        assert!(!plain.is_seq && !grown.is_seq);
        assert_eq!(grown.segments.len(), 3);
        for pair in grown.segments.windows(2) {
            let end = pair[0].offset + pair[0].relative_deadline;
            let gap = pair[1].offset.checked_sub(end).unwrap();
            // Up to the rounding of the segments' ends to whole nanoseconds.
            assert!(
                gap.abs_diff(us(1_000)) <= Duration::from_nanos(2),
                "{gap:?}"
            );
        }
        let last = grown.segments.last().unwrap();
        let end = last.offset + last.relative_deadline;
        assert!(end.abs_diff(Duration::from_millis(60)) <= Duration::from_nanos(2));
        assert!(grown.required > plain.required);
    }

    #[test]
    fn gaps_longer_than_the_slack_are_rejected() {
        // L = 50 of D = 60: room for two edges of at most 5 ms.
        let dag = diamond([5, 40, 40, 5], 60);
        let with_edge = |edge| {
            let overhead = Overhead {
                edge,
                ..Overhead::ZERO
            };
            fluid_dag(&dag, ms, &overhead, SlotCharge::default())
        };
        assert!(with_edge(us(4_000)).is_ok());
        assert_eq!(with_edge(us(6_000)).err(), Some(FluidDagError::Infeasible));
    }

    /// The certificate of [`plan_offline`]: in the table it returns, the
    /// slots that start in a job and segment, less their start-up cost,
    /// still hold the segment's work.
    #[test]
    fn a_settled_plan_covers_the_slots_it_has() {
        let dags = [
            diamond([5, 40, 40, 5], 60),
            diamond([3, 10, 12, 4], 40),
            diamond([2, 5, 5, 2], 20),
        ];
        let overhead = Overhead {
            edge: us(100),
            node: us(200),
            slot: us(150),
        };
        let layouts = [Layout::Wrap, Layout::KeepCpu];
        for (per_node, layout) in [true, false]
            .into_iter()
            .flat_map(|n| layouts.map(|l| (n, l)))
        {
            let plan = plan_offline(&dags, 4, per_node, ms, &overhead, layout).unwrap();
            assert!(plan.rounds > 1);
            let offline: Vec<OfflineDag> = dags
                .iter()
                .zip(&plan.charges)
                .map(|(dag, charge)| {
                    let dag = fluid_dag(dag, ms, &overhead, charge.get()).unwrap();
                    OfflineDag {
                        period: dag.period,
                        virtual_deadline: dag.virtual_deadline,
                        segments: dag.segments,
                    }
                })
                .collect();
            // The kernel gets the same table from the charges.
            assert_eq!(
                fluid_table::build_with(&offline, 4, per_node, layout).as_ref(),
                Ok(&plan.table)
            );
            for (slots, charge) in plan
                .table
                .slots_per_segment(&offline)
                .iter()
                .zip(&plan.charges)
            {
                assert_eq!(slots.len(), charge.per_segment.len());
                assert!(slots.iter().zip(&charge.per_segment).all(|(s, c)| s <= c));
            }
        }
    }

    const P99: Overhead = Overhead {
        edge: Duration::from_micros(277),
        node: Duration::from_micros(250),
        slot: Duration::from_micros(103),
    };

    /// Per-node slots, no slack.
    fn on(clusters: Clusters, layout: Layout) -> Options {
        Options {
            per_node: true,
            layout,
            clusters,
            max_slack: Duration::ZERO,
        }
    }

    fn shape(plan: &OfflinePlan) -> Vec<(usize, Vec<usize>)> {
        plan.clusters
            .iter()
            .map(|c| (c.cpus, c.dags.clone()))
            .collect()
    }

    /// The kernel's side of `plan`: it prepares every DAG from the charges
    /// and admits it, no segment has more slots than charged, and the table
    /// has each DAG only on its cluster's CPUs. Returns the kernel's DAGs.
    fn check_in_kernel(dags: &[DagData], pool_cpus: usize, plan: &OfflinePlan) -> Vec<OfflineDag> {
        let kernel = admit_offline(dags, pool_cpus, ms, &P99, &plan.charges).unwrap();
        assert_eq!(kernel.len(), dags.len());
        let kernel: Vec<OfflineDag> = kernel.into_iter().map(|dag| dag.offline).collect();
        for (slots, charge) in plan
            .table
            .slots_per_segment(&kernel)
            .iter()
            .zip(&plan.charges)
        {
            assert_eq!(slots.len(), charge.per_segment.len());
            assert!(slots.iter().zip(&charge.per_segment).all(|(s, c)| s <= c));
        }
        let mut first = 0;
        for cluster in &plan.clusters {
            for cpu in first..first + cluster.cpus {
                for entry in plan.table.spans.iter().flat_map(|span| &span.cpus[cpu]) {
                    let dag = usize::from(entry.dag);
                    assert!(entry.dag == fluid_table::NO_DAG || cluster.dags.contains(&dag));
                }
            }
            first += cluster.cpus;
        }
        assert!(first <= pool_cpus);
        for (jobs, dag) in plan.table.jobs_per_hyperperiod.iter().zip(&kernel) {
            let covered = dag.period.as_nanos() * u128::from(*jobs);
            assert_eq!(covered, u128::from(plan.table.hyperperiod_ns));
        }
        kernel
    }

    /// DAGs 0 and 2 have room for each other, DAG 1 in between has not: apart
    /// they need 2 + 2 + 2 CPUs, with 0 and 2 together 3 + 2.
    #[test]
    fn grouped_dags_share_cpus_only_when_apart_does_not_fit() {
        let dags = [
            diamond([1, 40, 40, 1], 60),
            diamond([5, 50, 50, 5], 65),
            diamond([1, 16, 16, 1], 30),
        ];
        for layout in [Layout::Wrap, Layout::KeepCpu] {
            let grouped = on(Clusters::Grouped, layout);
            let plan =
                |cpus, options: Options| plan_clusters(&dags, cpus, ms, &P99, &options).unwrap();
            let apart = plan(6, on(Clusters::PerDag, layout));
            assert_eq!(shape(&apart).len(), 3);
            let same = plan(6, grouped);
            assert_eq!(same.table, apart.table);
            assert_eq!(same.charges, apart.charges);

            let together = plan(5, grouped);
            assert_eq!(shape(&together), [(3, vec![0, 2]), (2, vec![1])]);
            check_in_kernel(&dags, 5, &together);
        }
    }

    #[test]
    fn the_partition_with_the_most_parts_wins_then_the_fewest_cpus() {
        // Subsets of three DAGs: {0} {1} {01} {2} {02} {12} {012}.
        let cpus = |n: [usize; 7]| -> Vec<Option<usize>> {
            [None]
                .into_iter()
                .chain(n.map(|n| Some(n).filter(|&n| n > 0)))
                .collect()
        };
        let costs = cpus([2, 2, 3, 2, 3, 3, 4]);
        assert_eq!(best_partition(&costs, 6), Some(vec![1, 2, 4]));
        assert_eq!(best_partition(&costs, 4), Some(vec![7]));
        assert_eq!(best_partition(&costs, 3), None);
        let costs = cpus([2, 2, 0, 3, 4, 3, 0]);
        assert_eq!(best_partition(&costs, 6), Some(vec![1, 6]));
    }

    #[test]
    fn slack_ends_the_plan_early_on_the_same_cpus() {
        let dags = [
            diamond([1, 40, 40, 1], 60),
            diamond([5, 50, 50, 5], 65),
            diamond([1, 20, 20, 1], 30),
            diamond([2, 2, 2, 2], 100),
        ];
        for (cpus, clusters) in [
            (8, Clusters::PerDag),
            (6, Clusters::Grouped),
            (8, Clusters::None),
        ] {
            let plan = |max_slack| {
                let options = Options {
                    max_slack,
                    ..on(clusters, Layout::KeepCpu)
                };
                plan_clusters(&dags, cpus, ms, &P99, &options).unwrap()
            };
            let loose = plan(Duration::ZERO);
            let loose_dags = check_in_kernel(&dags, cpus, &loose);
            for max in [us(300), Duration::MAX] {
                let tight = plan(max);
                assert_eq!(shape(&tight), shape(&loose));
                let tight_dags = check_in_kernel(&dags, cpus, &tight);
                for ((charge, tight), loose) in
                    tight.charges.iter().zip(&tight_dags).zip(&loose_dags)
                {
                    assert!(charge.slack <= max);
                    assert_eq!(tight.period, loose.period);
                    assert_eq!(
                        tight.virtual_deadline + charge.slack,
                        loose.virtual_deadline
                    );
                    let last = tight.segments.last().unwrap();
                    assert!(last.offset + last.relative_deadline <= tight.virtual_deadline);
                }
                let least = tight.charges.iter().map(|c| c.slack).min().unwrap();
                assert!(least >= us(300), "{least:?}");
            }
        }
    }

    /// Without room to finish earlier the plan stays as it is.
    #[test]
    fn a_full_cluster_has_no_slack() {
        let full = [dag(&[10, 10], &[(0, 1)], 20)];
        let options = Options {
            max_slack: Duration::MAX,
            ..on(Clusters::PerDag, Layout::Wrap)
        };
        let plan = plan_clusters(&full, 2, ms, &Overhead::ZERO, &options).unwrap();
        assert_eq!(plan.charges[0].slack, Duration::ZERO);
        assert_eq!(shape(&plan), [(1, vec![0])]);
    }

    /// Alone on its CPUs a segment is one DP, in which a thread is split at
    /// most once: two slots, whatever the other DAGs are. So the capacity
    /// with two slots charged everywhere, rounded up, is always enough.
    #[test]
    fn a_cluster_needs_no_more_than_two_slots_per_thread() {
        let edges = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)];
        let mut parallel = 0;
        for i in 0..60 {
            let dag = dag(&[3 + i % 7, 31 + i, 37 + i % 13, 29, 5], &edges, 80 + i);
            for layout in [Layout::Wrap, Layout::KeepCpu] {
                let set = core::slice::from_ref(&dag);
                let plan = plan_clusters(set, 14, ms, &P99, &on(Clusters::PerDag, layout)).unwrap();
                assert!(plan.charges[0].per_segment.iter().all(|&slots| slots <= 2));
                let two = SlotCharge {
                    parallel: plan.charges[0].parallel,
                    per_segment: &[2; 8],
                    ..SlotCharge::default()
                };
                parallel += usize::from(two.parallel);
                let most = fluid_dag(&dag, ms, &P99, two).unwrap().required;
                assert!(plan.clusters[0].cpus as f64 <= most.ceil(), "{most}");
            }
        }
        assert!(parallel > 50);
    }

    #[test]
    fn clusters_keep_the_dags_apart() {
        let dags = [
            diamond([5, 40, 40, 5], 60),
            diamond([2, 5, 5, 2], 20),
            diamond([3, 30, 32, 4], 50),
        ];
        for (per_node, layout) in [(true, Layout::KeepCpu), (false, Layout::Wrap)] {
            let options = Options {
                per_node,
                ..on(Clusters::PerDag, layout)
            };
            let plan = plan_clusters(&dags, 6, ms, &P99, &options).unwrap();
            assert_eq!(shape(&plan), [(2, vec![0]), (1, vec![1]), (2, vec![2])]);
            assert_eq!(plan.table.cpus, 6);
            let owner = [Some(0), Some(0), Some(1), Some(2), Some(2), None];
            for span in &plan.table.spans {
                for (list, owner) in span.cpus.iter().zip(owner) {
                    assert!(
                        list.iter()
                            .all(|e| e.dag == fluid_table::NO_DAG || Some(e.dag) == owner)
                    );
                }
            }
            // The kernel prepares the DAGs from the charges and admits them
            // against the whole pool.
            let kernel = admit_offline(&dags, 5, ms, &P99, &plan.charges).unwrap();
            assert_eq!(kernel.len(), 3);
            let offline: Vec<OfflineDag> = kernel.into_iter().map(|dag| dag.offline).collect();
            for (slots, charge) in plan
                .table
                .slots_per_segment(&offline)
                .iter()
                .zip(&plan.charges)
            {
                assert!(slots.iter().zip(&charge.per_segment).all(|(s, c)| s <= c));
            }
        }
    }

    #[test]
    fn dags_that_do_not_fit_apart_share_the_pool() {
        // Capacity below 1.5 each: two CPUs each apart, three together.
        let dags = [diamond([1, 40, 40, 1], 60), diamond([1, 40, 40, 1], 60)];
        let zero = Overhead::ZERO;
        let options = on(Clusters::PerDag, Layout::Wrap);
        let plan = |cpus| plan_clusters(&dags, cpus, ms, &zero, &options).unwrap();
        assert_eq!(shape(&plan(4)), [(2, vec![0]), (2, vec![1])]);
        let shared = plan(3);
        assert!(shared.clusters.is_empty());
        let without = plan_offline(&dags, 3, true, ms, &zero, Layout::Wrap).unwrap();
        assert_eq!(shared.table, without.table);
    }

    /// The worked example of the paper's Algorithm 1 (one time unit = 10 ms):
    /// 2 + 1 CPUs, one slot per segment thread and per `τ_seq` job, two
    /// rounds. On two CPUs one DAG would still fit, but the set is rejected.
    #[test]
    fn the_papers_example_is_planned_as_a_whole_or_rejected() {
        let dags = [diamond([20, 40, 40, 20], 100), dag(&[6, 6], &[(0, 1)], 50)];
        let overhead = Overhead {
            node: us(1_000),
            edge: us(2_000),
            slot: us(1_000),
        };
        let options = on(Clusters::PerDag, Layout::KeepCpu);
        let plan = plan_clusters(&dags, 3, ms, &overhead, &options).unwrap();
        assert_eq!(shape(&plan), [(2, vec![0]), (1, vec![1])]);
        assert_eq!(plan.rounds, 2);
        assert_eq!(plan.charges[0].per_segment, [1, 1, 1]);
        assert_eq!(plan.charges[1].per_segment, [1]);
        let capacity = [2.0 * 42.0 / 52.0, 15.0 / 50.0];
        for ((dag, charge), capacity) in dags.iter().zip(&plan.charges).zip(capacity) {
            let required = fluid_dag(dag, ms, &overhead, charge.get())
                .unwrap()
                .required;
            assert!((required - capacity).abs() < 1e-9, "{required}");
        }

        for clusters in [Clusters::None, Clusters::PerDag, Clusters::Grouped] {
            let options = on(clusters, Layout::KeepCpu);
            let two = plan_clusters(&dags, 2, ms, &overhead, &options);
            assert_eq!(two.err(), Some(PlanError::NotAdmitted { dag: 1 }));
            // The first DAG alone does fit.
            assert!(plan_clusters(&dags[..1], 2, ms, &overhead, &options).is_ok());
        }
    }

    /// Segments whose lengths are not whole nanoseconds: each still ends
    /// exactly where the next one starts, the last at `D*`.
    #[test]
    fn segments_meet_to_the_nanosecond() {
        let edges = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)];
        let mut segments = 0;
        for i in 0..50 {
            let dag = dag(
                &[3 + i % 7, 11 + i, 17 + i % 13, 29, 5],
                &edges,
                61 + i % 11,
            );
            for overhead in [
                Overhead::ZERO,
                Overhead {
                    slot: us(103),
                    node: us(250),
                    edge: Duration::ZERO,
                },
            ] {
                let charge = SlotCharge {
                    parallel: true,
                    per_segment: &[],
                    ..SlotCharge::default()
                };
                let Ok(fluid) = fluid_dag(&dag, ms, &overhead, charge) else {
                    continue;
                };
                assert!(!fluid.is_seq);
                let mut at = Duration::ZERO;
                for segment in &fluid.segments {
                    assert_eq!(segment.offset, at);
                    at += segment.relative_deadline;
                    segments += 1;
                }
                assert_eq!(at, fluid.virtual_deadline);
            }
        }
        assert!(segments > 100);
    }

    /// Supply minus start-up cost, summed from the table itself: every job
    /// of a `τ_seq` gets its whole execution time.
    #[test]
    fn a_sequential_job_gets_its_work_after_the_overheads() {
        let dags = [
            diamond([5, 10, 10, 5], 100),
            diamond([2, 5, 5, 2], 20),
            diamond([5, 40, 40, 5], 60),
        ];
        let overhead = Overhead {
            edge: us(50),
            node: us(200),
            slot: us(150),
        };
        let plan = plan_offline(&dags, 3, true, ms, &overhead, Layout::Wrap).unwrap();
        let mut supply = alloc::collections::BTreeMap::new();
        for cpu in 0..plan.table.cpus {
            let mut entries: Vec<_> = plan
                .table
                .spans
                .iter()
                .flat_map(|span| span.cpus[cpu].iter().copied())
                .collect();
            entries.dedup_by_key(|e| (e.dag, e.node, e.job));
            let ends = entries
                .iter()
                .skip(1)
                .map(|e| e.at_ns)
                .chain([plan.table.hyperperiod_ns]);
            for (entry, end) in entries.iter().zip(ends) {
                if entry.dag < 2 {
                    assert_eq!(entry.node, ANY_NODE);
                    *supply.entry((entry.dag, entry.job)).or_insert(0i128) +=
                        i128::from(end - entry.at_ns) - 150_000;
                }
            }
        }
        assert_eq!(supply.len(), 300 / 100 + 300 / 20);
        for (&(dag, job), &supply) in &supply {
            // Work plus four hand-overs, up to rounding.
            let need = [30_800_000, 14_800_000][usize::from(dag)];
            assert!(supply >= need - 100, "dag {dag} job {job}: {supply}");
        }
    }

    #[test]
    fn a_task_set_without_room_for_its_slots_is_rejected() {
        // Exactly full: 2 CPUs for 2.0.
        let full = [dag(&[10, 10], &[(0, 1)], 20), dag(&[10, 10], &[(0, 1)], 20)];
        let plain = plan_offline(&full, 2, true, ms, &Overhead::ZERO, Layout::Wrap).unwrap();
        assert_eq!((plain.charges.len(), plain.rounds), (2, 1));
        let overhead = Overhead {
            slot: us(100),
            ..Overhead::ZERO
        };
        assert_eq!(
            plan_offline(&full, 2, true, ms, &overhead, Layout::Wrap).err(),
            Some(PlanError::NotAdmitted { dag: 0 })
        );
    }
}
