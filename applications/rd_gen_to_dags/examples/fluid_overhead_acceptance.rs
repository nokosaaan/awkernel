//! How many task sets of a `theory_vs_reality` manifest DAG-Fluid still
//! accepts when its plan leaves room for run-time overheads: the same
//! admission and offline switch table as a kernel build with
//! `RD_GEN_FLUID_{EDGE,NODE,SLOT}_US` (`fluid_offline::plan_offline`). A task
//! set is accepted if every DAG is admitted and the table exists.
//!
//! Usage: `fluid_overhead_acceptance <manifest.jsonl> <pool_cpus>
//! <dag|node> <edge_us>,<node_us>,<slot_us>... [--every N] [--keep-cpu]
//! [--clusters | --grouped] [--slack <us>|max] [--verbose]`
//!
//! `--every N` uses each N-th task set only; `--keep-cpu` plans with
//! `RD_GEN_FLUID_LAYOUT=keep_cpu`, `--clusters` with
//! `RD_GEN_FLUID_CLUSTERS=per_dag` and `--grouped` with `grouped`
//! (`on_clusters`: accepted without sharing the whole pool), `--slack` with
//! `RD_GEN_FLUID_SLACK_US`; `--verbose` prints one line per task set. The YAML's time unit is taken as milliseconds.

extern crate alloc;

#[path = "../src/dag_stats.rs"]
#[allow(dead_code)]
mod dag_stats;
#[path = "../src/fluid_offline.rs"]
mod fluid_offline;
#[path = "../src/parse_yaml.rs"]
#[allow(dead_code)]
mod parse_yaml;

use awkernel_async_lib::dag_sched::fluid_table::Layout;
use fluid_offline::{Clusters, Options, Overhead, PlanError, plan_clusters};
use std::{
    collections::BTreeMap,
    env, fs,
    process::ExitCode,
    sync::Mutex,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

struct TaskSet {
    u_norm: String,
    files: Vec<String>,
}

/// The text after `"key":` in one manifest line.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let start = line.find(&format!("\"{key}\":"))? + key.len() + 3;
    line.get(start..)
}

fn quoted(text: &str) -> Vec<String> {
    text.split('"')
        .skip(1)
        .step_by(2)
        .map(String::from)
        .collect()
}

fn parse_line(line: &str) -> Option<TaskSet> {
    let u_norm = field(line, "u_norm")?.split(',').next()?.to_string();
    let dir = quoted(field(line, "dags_dir")?).into_iter().next()?;
    let files = quoted(field(line, "dags")?.split(']').next()?)
        .into_iter()
        .map(|file| format!("{dir}/{file}"))
        .collect();
    Some(TaskSet { u_norm, files })
}

fn parse_overhead(arg: &str) -> Option<Overhead> {
    let us: Vec<f64> = arg
        .split(',')
        .map(|v| v.parse().ok().filter(|v| *v >= 0.0))
        .collect::<Option<_>>()?;
    let [edge, node, slot] = us[..] else {
        return None;
    };
    let duration = |us: f64| Duration::try_from_secs_f64(us / 1e6).ok();
    Some(Overhead {
        edge: duration(edge)?,
        node: duration(node)?,
        slot: duration(slot)?,
    })
}

#[derive(Default)]
struct Tally {
    total: usize,
    accepted: usize,
    not_admitted: usize,
    table: usize,
    unsettled: usize,
    most_rounds: usize,
    on_clusters: usize,
}

fn main() -> ExitCode {
    let mut args: Vec<String> = env::args().skip(1).collect();
    let verbose = args.iter().any(|a| a == "--verbose");
    let layout = if args.iter().any(|a| a == "--keep-cpu") {
        Layout::KeepCpu
    } else {
        Layout::Wrap
    };
    let clusters = if args.iter().any(|a| a == "--grouped") {
        Clusters::Grouped
    } else if args.iter().any(|a| a == "--clusters") {
        Clusters::PerDag
    } else {
        Clusters::None
    };
    args.retain(|a| !["--verbose", "--keep-cpu", "--clusters", "--grouped"].contains(&a.as_str()));
    let mut max_slack = Some(Duration::ZERO);
    if let Some(i) = args.iter().position(|a| a == "--slack") {
        max_slack = match args.get(i + 1).map(String::as_str) {
            Some("max") => Some(Duration::MAX),
            us => us.and_then(|us| us.parse().ok()).map(Duration::from_micros),
        };
        args.drain(i..(i + 2).min(args.len()));
    }
    let mut every = 1;
    if let Some(i) = args.iter().position(|a| a == "--every") {
        every = args.get(i + 1).and_then(|n| n.parse().ok()).unwrap_or(0);
        args.drain(i..(i + 2).min(args.len()));
    }
    let overheads: Option<Vec<Overhead>> = args.iter().skip(3).map(|a| parse_overhead(a)).collect();
    let (Some(manifest), Some(Ok(cpus)), Some(mode), Some(overheads), Some(max_slack), true) = (
        args.first(),
        args.get(1).map(|n| n.parse::<usize>()),
        args.get(2)
            .filter(|m| ["dag", "node"].contains(&m.as_str())),
        overheads.filter(|o| !o.is_empty()),
        max_slack,
        every > 0,
    ) else {
        eprintln!(
            "usage: fluid_overhead_acceptance <manifest.jsonl> <pool_cpus> <dag|node> <edge_us>,<node_us>,<slot_us>... [--every N] [--keep-cpu] [--clusters | --grouped] [--slack <us>|max] [--verbose]"
        );
        return ExitCode::from(2);
    };
    let options = Options {
        per_node: mode == "node",
        layout,
        clusters,
        max_slack,
    };

    let text = fs::read_to_string(manifest).expect("cannot read the manifest");
    let sets: Vec<TaskSet> = text
        .lines()
        .step_by(every)
        .map(|line| parse_line(line).expect("malformed manifest line"))
        .collect();

    let next = AtomicUsize::new(0);
    let tallies: Mutex<BTreeMap<(usize, String), Tally>> = Mutex::default();
    let workers = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(set) = sets.get(i) else { break };
                    let yamls: Vec<String> = set
                        .files
                        .iter()
                        .map(|file| fs::read_to_string(file).expect("cannot read a DAG file"))
                        .collect();
                    let yamls: Vec<&str> = yamls.iter().map(String::as_str).collect();
                    let dags = parse_yaml::parse_dags(&yamls).expect("cannot parse a DAG file");
                    for (o, overhead) in overheads.iter().enumerate() {
                        let unit = |v: f64| Duration::try_from_secs_f64(v / 1e3).ok();
                        let plan = plan_clusters(&dags, cpus, unit, overhead, &options);
                        let n = dags.len();
                        if verbose {
                            let result = match &plan {
                                Ok(p) => format!(
                                    "admitted {n}/{n} rounds {} spans {} shortest {} us clusters {:?} slack_us {:?}",
                                    p.rounds,
                                    p.table.spans.len(),
                                    p.table.min_span_ns() / 1000,
                                    p.clusters
                                        .iter()
                                        .map(|c| (c.cpus, &c.dags))
                                        .collect::<Vec<_>>(),
                                    p.charges
                                        .iter()
                                        .map(|c| c.slack.as_micros())
                                        .collect::<Vec<_>>()
                                ),
                                Err(e) => format!("{e:?}"),
                            };
                            println!("set {} u {} overhead {o}: {result}", i * every, set.u_norm);
                        }
                        let mut tallies = tallies.lock().unwrap();
                        let tally = tallies.entry((o, set.u_norm.clone())).or_default();
                        tally.total += 1;
                        match plan {
                            Ok(plan) => {
                                tally.most_rounds = tally.most_rounds.max(plan.rounds);
                                tally.accepted += 1;
                                tally.on_clusters += usize::from(!plan.clusters.is_empty());
                            }
                            Err(PlanError::NotAdmitted { .. }) => tally.not_admitted += 1,
                            Err(PlanError::Table(_)) => tally.table += 1,
                            Err(PlanError::SlotsNotSettled) => tally.unsettled += 1,
                        }
                    }
                }
            });
        }
    });

    println!(
        "edge_us,node_us,slot_us,u_norm,task_sets,accepted,not_admitted,no_table,slots_not_settled,most_rounds,on_clusters"
    );
    for ((o, u_norm), t) in tallies.into_inner().unwrap() {
        let us = |d: Duration| d.as_nanos() as f64 / 1e3;
        let o = overheads[o];
        println!(
            "{},{},{},{u_norm},{},{},{},{},{},{},{}",
            us(o.edge),
            us(o.node),
            us(o.slot),
            t.total,
            t.accepted,
            t.not_admitted,
            t.table,
            t.unsettled,
            t.most_rounds,
            t.on_clusters
        );
    }
    ExitCode::SUCCESS
}
