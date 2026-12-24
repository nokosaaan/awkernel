//! Generates `$OUT_DIR/dag_files.rs`, a `DAG_FILES: &[&str]` constant with one
//! `include_str!` entry per `dag_<N>.yaml` found under [`DAGS_DIR`], instead
//! of requiring one hand-written `include_str!` constant per file in
//! `lib.rs`. Runs on the host with `std` regardless of the crate's own
//! `#![no_std]` (Cargo always builds `build.rs` as a normal host binary).
//!
//! For DAG-Fluid's time-driven dispatch (feature `dagfluid` without
//! `dagfluid_event`) it also generates `$OUT_DIR/fluid_table.rs`: it admits
//! the DAGs exactly as the kernel will (`src/fluid_offline.rs`, shared with
//! the kernel build) and plans one hyperperiod of DP-Wrap switch points
//! (`awkernel_async_lib::dag_sched::fluid_table::build`, the kernel's own
//! planning code) for `RD_GEN_FLUID_POOL_CPUS` pool CPUs, leaving room for
//! the run-time costs `RD_GEN_FLUID_EDGE_US`, `RD_GEN_FLUID_NODE_US` and
//! `RD_GEN_FLUID_SLOT_US` (`fluid_offline::Overhead`; 0 by default).
//! `RD_GEN_FLUID_LAYOUT` chooses where the threads go inside each DP,
//! `RD_GEN_FLUID_CLUSTERS` which DAGs share CPUs (`per_dag`, `grouped`), and
//! `RD_GEN_FLUID_SLACK_US` how early each DAG is planned to finish.

extern crate alloc;

#[allow(dead_code)]
#[path = "src/dag_stats.rs"]
mod dag_stats;
#[path = "src/fluid_offline.rs"]
mod fluid_offline;
#[allow(dead_code)]
#[path = "src/parse_yaml.rs"]
mod parse_yaml;

use awkernel_async_lib::dag_sched::fluid_table::Layout;
use fluid_offline::Clusters;
use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Duration,
};

/// Number of DAG-pool CPUs the offline table is planned for when
/// `RD_GEN_FLUID_POOL_CPUS` is unset: 16 CPUs (the evaluation machine with
/// `smt_disable`, and `make qemu-x86_64`) minus the primary CPU and the
/// regular-pool CPU. The kernel refuses a table planned for a different
/// pool size.
const DEFAULT_FLUID_POOL_CPUS: usize = 14;

/// Seconds per unit of the YAML's times, from the crate's time-unit feature
/// (milliseconds by default, as `src/time_unit.rs`).
fn units_per_sec() -> f64 {
    let has = |feature: &str| env::var_os(format!("CARGO_FEATURE_{feature}")).is_some();
    if has("SECONDS") {
        1.0
    } else if has("MICROSECONDS") {
        1_000_000.0
    } else if has("NANOSECONDS") {
        1_000_000_000.0
    } else {
        1_000.0
    }
}

/// The run-time costs the plan leaves room for, in microseconds (fractions
/// allowed), 0 if unset. A value that does not parse fails the build: taking
/// it as 0 would silently measure another plan.
fn overhead_from_env() -> fluid_offline::Overhead {
    let read = |name: &str| {
        println!("cargo:rerun-if-env-changed={name}");
        let Ok(value) = env::var(name) else {
            return Duration::ZERO;
        };
        value
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|us| (0.0..=1_000_000.0).contains(us))
            .and_then(|us| Duration::try_from_secs_f64(us / 1e6).ok())
            .unwrap_or_else(|| panic!("{name}={value:?} is not a number of microseconds"))
    };
    fluid_offline::Overhead {
        edge: read("RD_GEN_FLUID_EDGE_US"),
        node: read("RD_GEN_FLUID_NODE_US"),
        slot: read("RD_GEN_FLUID_SLOT_US"),
    }
}

/// `RD_GEN_FLUID_LAYOUT`: `wrap` (default) or `keep_cpu`.
fn layout_from_env() -> Layout {
    println!("cargo:rerun-if-env-changed=RD_GEN_FLUID_LAYOUT");
    match env::var("RD_GEN_FLUID_LAYOUT").as_deref() {
        Err(env::VarError::NotPresent) | Ok("wrap") => Layout::Wrap,
        Ok("keep_cpu") => Layout::KeepCpu,
        other => panic!("RD_GEN_FLUID_LAYOUT={other:?} is neither wrap nor keep_cpu"),
    }
}

/// `RD_GEN_FLUID_CLUSTERS`: `none` (default, all DAGs share the pool) or
/// `per_dag` or `grouped` (`fluid_offline::Clusters`).
fn clusters_from_env() -> Clusters {
    println!("cargo:rerun-if-env-changed=RD_GEN_FLUID_CLUSTERS");
    match env::var("RD_GEN_FLUID_CLUSTERS").as_deref() {
        Err(env::VarError::NotPresent) | Ok("none") => Clusters::None,
        Ok("per_dag") => Clusters::PerDag,
        Ok("grouped") => Clusters::Grouped,
        other => panic!("RD_GEN_FLUID_CLUSTERS={other:?} is none of none, per_dag and grouped"),
    }
}

/// `RD_GEN_FLUID_SLACK_US`: the most microseconds each DAG is planned to
/// finish before its deadline (0 if unset), or `max` for as many as its CPUs
/// allow (`fluid_offline::Options::max_slack`).
fn max_slack_from_env() -> Duration {
    println!("cargo:rerun-if-env-changed=RD_GEN_FLUID_SLACK_US");
    match env::var("RD_GEN_FLUID_SLACK_US").as_deref() {
        Err(env::VarError::NotPresent) => Duration::ZERO,
        Ok("max") => Duration::MAX,
        Ok(us) if us.parse::<u32>().is_ok() => {
            Duration::from_micros(us.parse().expect("checked above"))
        }
        other => panic!(
            "RD_GEN_FLUID_SLACK_US={other:?} is neither a whole number of microseconds nor max"
        ),
    }
}

/// Write `$OUT_DIR/fluid_table.rs` for the DAG files `contents` (in
/// `DAG_FILES` order).
fn generate_fluid_table(contents: &[String], out_dir: &Path, overhead: &fluid_offline::Overhead) {
    println!("cargo:rerun-if-env-changed=RD_GEN_FLUID_POOL_CPUS");
    let pool_cpus = env::var("RD_GEN_FLUID_POOL_CPUS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_FLUID_POOL_CPUS);
    let per_node = env::var_os("CARGO_FEATURE_DAGFLUID_NODE").is_some();
    let layout = layout_from_env();
    let options = fluid_offline::Options {
        per_node,
        layout,
        clusters: clusters_from_env(),
        max_slack: max_slack_from_env(),
    };
    let units = units_per_sec();
    // Same conversion as `time_unit::convert_duration_f64`.
    let unit = move |v: f64| Duration::try_from_secs_f64(v / units).ok();

    let module = "awkernel_async_lib::dag_sched::fluid_table";
    let result_type =
        format!("Result<(&'static {module}::FluidTable, &'static [usize]), &'static str>");
    let files: Vec<&str> = contents.iter().map(String::as_str).collect();
    let mut charges = Vec::new();
    let mut clusters = Vec::new();
    let mut generated = match parse_yaml::parse_dags(&files) {
        Err(e) => format!(
            "pub(crate) static FLUID_TABLE_RESULT: {result_type} = Err({:?});\n",
            format!("cannot parse the DAG files: {e}")
        ),
        Ok(dags) => {
            match fluid_offline::plan_clusters(&dags, pool_cpus, unit, overhead, &options) {
                Ok(plan) => {
                    // All of them, or there is no plan.
                    let admitted: Vec<usize> = (0..dags.len()).collect();
                    let table = &plan.table;
                    let entries: usize = table
                        .spans
                        .iter()
                        .flat_map(|span| span.cpus.iter())
                        .map(Vec::len)
                        .sum();
                    println!(
                        "cargo:warning=DAG-Fluid offline table: DAG files {admitted:?} on {pool_cpus} CPUs, hyperperiod {} ns, {} spans (shortest {} us), {entries} entries{}, layout {layout:?}",
                        table.hyperperiod_ns,
                        table.spans.len(),
                        table.min_span_ns() / 1000,
                        if per_node { " (per node)" } else { "" }
                    );
                    if *overhead != fluid_offline::Overhead::ZERO {
                        println!(
                            "cargo:warning=DAG-Fluid overhead: {overhead:?}, admitted {} of {} DAGs, {} rounds",
                            admitted.len(),
                            dags.len(),
                            plan.rounds
                        );
                    }
                    let mut code = table.to_rust(module, "FLUID_TABLE");
                    code.push_str(&format!(
                        "pub(crate) static FLUID_TABLE_RESULT: {result_type} = Ok((&FLUID_TABLE, &{admitted:?}));\n"
                    ));
                    let asked = options.clusters != Clusters::None;
                    if asked && plan.clusters.is_empty() {
                        println!(
                            "cargo:warning=DAG-Fluid clusters: they do not fit into {pool_cpus} CPUs, all DAGs share the pool"
                        );
                    } else if asked {
                        let clusters: Vec<String> = plan
                            .clusters
                            .iter()
                            .map(|c| format!("{} CPUs for DAG files {:?}", c.cpus, c.dags))
                            .collect();
                        println!("cargo:warning=DAG-Fluid clusters: {}", clusters.join(", "));
                    }
                    if !options.max_slack.is_zero() {
                        let slack: Vec<u128> =
                            plan.charges.iter().map(|c| c.slack.as_micros()).collect();
                        println!(
                            "cargo:warning=DAG-Fluid slack before each deadline: {slack:?} us"
                        );
                    }
                    charges = plan.charges;
                    clusters = plan.clusters;
                    code
                }
                Err(e) => {
                    let reason = format!(
                        "{} DAG files on {pool_cpus} CPUs rejected by the offline table ({overhead:?}): {e:?}",
                        dags.len()
                    );
                    println!("cargo:warning=DAG-Fluid: {reason}");
                    format!(
                        "pub(crate) static FLUID_TABLE_RESULT: {result_type} = Err({reason:?});\n"
                    )
                }
            }
        }
    };
    // The kernel prepares each DAG again and must get the same result.
    generated.push_str(&format!(
        "pub(crate) static FLUID_OVERHEAD: fluid_offline::Overhead = fluid_offline::Overhead {{ \
         edge: core::time::Duration::from_nanos({}), \
         node: core::time::Duration::from_nanos({}), \
         slot: core::time::Duration::from_nanos({}) }};\n",
        overhead.edge.as_nanos(),
        overhead.node.as_nanos(),
        overhead.slot.as_nanos()
    ));
    generated.push_str(
        "pub(crate) static FLUID_SLOT_CHARGES: &[fluid_offline::SlotCharge<'static>] = &[\n",
    );
    for charge in &charges {
        generated.push_str(&format!(
            "    fluid_offline::SlotCharge {{ parallel: {}, per_segment: &{:?}, \
             slack: core::time::Duration::from_nanos({}) }},\n",
            charge.parallel,
            charge.per_segment,
            charge.slack.as_nanos()
        ));
    }
    generated.push_str("];\n");
    generated.push_str("pub(crate) static FLUID_CLUSTERS: &[(usize, &[usize])] = &[");
    for cluster in &clusters {
        generated.push_str(&format!("({}, &{:?}), ", cluster.cpus, cluster.dags));
    }
    generated.push_str("];\n");
    fs::write(out_dir.join("fluid_table.rs"), generated)
        .expect("failed to write generated fluid_table.rs");
}

/// Folder to load every `dag_<N>.yaml` file from (searched recursively).
/// Overridable via the `RD_GEN_DAGS_DIR` environment variable at build time
/// (e.g. `RD_GEN_DAGS_DIR=/path/to/generated/DAGs cargo build ...`) so an
/// automation pipeline can point the kernel at a freshly-generated RD-Gen
/// output directory without editing this file; falls back to this fixed
/// path — the staging directory `scripts/real_machine_trial.py` fills with
/// the DAGs of one offline-tested trial (a `trials.jsonl` record) — when
/// unset, so a plain `make x86_64` boots the last staged task set.
const DEFAULT_DAGS_DIR: &str = "/home/nokosan/azumi-lab/RD-Gen/test/awkernel_staged";

/// True for `dag_<N>.yaml`/`.yml` files. RD-Gen writes sibling files in the
/// same directory that are not DAG definitions (e.g. `combination_log.yaml`,
/// `dag_<N>.png`/`.eps` renders); `parse_yaml::parse_dags` fails the entire
/// batch on the first file that isn't a single-document DAG YAML, so those
/// must be filtered out here rather than left for it to reject at runtime.
fn is_dag_yaml(path: &Path) -> bool {
    let is_yaml = path
        .extension()
        .is_some_and(|ext| ext == "yaml" || ext == "yml");
    let is_dag_named = path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("dag_"));
    is_yaml && is_dag_named
}

/// The `<N>` in `dag_<N>.yaml`, used to sort files in the natural order
/// RD-Gen generates them in (0, 1, 2, ..., 10, ...) rather than the
/// lexicographic order their filenames sort in (0, 1, 10, 11, ..., 2, ...).
/// Falls back to `usize::MAX` (sorted last) for a name that doesn't fit the
/// pattern, rather than failing the build over a cosmetic ordering detail.
fn dag_index(path: &Path) -> usize {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .and_then(|stem| stem.strip_prefix("dag_"))
        .and_then(|n| n.parse().ok())
        .unwrap_or(usize::MAX)
}

fn collect_dag_yaml_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_dag_yaml_files(&path, out);
        } else if is_dag_yaml(&path) {
            out.push(path);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=RD_GEN_DAGS_DIR");
    let dags_dir = env::var("RD_GEN_DAGS_DIR").unwrap_or_else(|_| DEFAULT_DAGS_DIR.to_string());
    println!("cargo:rerun-if-changed={dags_dir}");

    let mut files = Vec::new();
    collect_dag_yaml_files(Path::new(&dags_dir), &mut files);
    files.sort_by_key(|path| dag_index(path));

    assert!(
        !files.is_empty(),
        "no dag_<N>.yaml files found under DAGS_DIR ({dags_dir})"
    );

    let mut generated = String::from(
        "// Auto-generated by build.rs from DAGS_DIR -- do not edit by hand.\n\
         pub(crate) static DAG_FILES: &[&str] = &[\n",
    );
    let mut contents: Vec<String> = Vec::with_capacity(files.len());
    for file in &files {
        // A trailing newline is required by the yaml_peg specification, as
        // in `DAG_FILES` below.
        let text = fs::read_to_string(file).expect("failed to read a DAG file");
        contents.push(format!("{text}\n"));
        println!("cargo:rerun-if-changed={}", file.display());
        // A trailing newline is required by the yaml_peg specification.
        generated.push_str(&format!("    concat!(include_str!({file:?}), \"\\n\"),\n"));
    }
    generated.push_str("];\n");

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set by cargo");
    fs::write(Path::new(&out_dir).join("dag_files.rs"), generated)
        .expect("failed to write generated dag_files.rs");

    let has = |feature: &str| env::var_os(format!("CARGO_FEATURE_{feature}")).is_some();
    if has("DAGFLUID") {
        let overhead = overhead_from_env();
        if !has("DAGFLUID_EVENT") {
            generate_fluid_table(&contents, Path::new(&out_dir), &overhead);
        } else {
            assert!(
                overhead == fluid_offline::Overhead::ZERO,
                "RD_GEN_FLUID_*_US need the offline table, which dagfluid_event does not use"
            );
            assert!(
                layout_from_env() == Layout::Wrap
                    && clusters_from_env() == Clusters::None
                    && max_slack_from_env().is_zero(),
                "RD_GEN_FLUID_LAYOUT, RD_GEN_FLUID_CLUSTERS and RD_GEN_FLUID_SLACK_US need the offline table, which dagfluid_event does not use"
            );
        }
    }
}
