#![no_std]
extern crate alloc;

mod build_dag;
mod parse_yaml;
mod time_unit;

use alloc::vec;
use awkernel_async_lib::{dag::finish_create_dags, scheduler::SchedulerType};
use awkernel_lib::delay::wait_millisec;
use build_dag::build_dag;

// The DAG files under `RD_GEN_DAGS_DIR`, embedded by build.rs; defines
// `pub(crate) static DAG_FILES: &[&str]`.
include!(concat!(env!("OUT_DIR"), "/dag_files.rs"));

/// The DAGs use the same scheduler as the services by default.
/// Only schedulers for DAGs can be defined here.
#[cfg(not(feature = "gedf"))]
fn get_configured_scheduler_type(_dag_data: &parse_yaml::DagData) -> Option<SchedulerType> {
    Some(SchedulerType::system_service())
}

/// `gedf`: global EDF over the DAG pool, with no admission test, so that an
/// overloaded task set shows up as deadline misses at run time. The relative
/// deadline is the end-to-end deadline of the sink, in the time unit of the
/// YAML files. (The deadline of a DAG node is that of its job, which the DAG
/// sets from the sink's deadline, so this value only labels the type.)
#[cfg(feature = "gedf")]
fn get_configured_scheduler_type(dag_data: &parse_yaml::DagData) -> Option<SchedulerType> {
    let relative_deadline = dag_data
        .get_nodes()
        .iter()
        .find(|node| node.is_sink())
        .and_then(|node| node.get_end_to_end_deadline())?;
    Some(SchedulerType::EDF(
        relative_deadline,
        awkernel_async_lib::scheduler::global_dag_cpu_set(),
    ))
}

pub async fn run() {
    wait_millisec(1000);
    time_unit::log_execution_mode();

    if DAG_FILES.is_empty() {
        log::warn!("rd_gen_to_dags: no DAG file is embedded (RD_GEN_DAGS_DIR)");
        return;
    }

    let dags_data = match parse_yaml::parse_dags(DAG_FILES) {
        Ok(data) => data,
        Err(e) => {
            log::error!("Failed to parse YAML: {e}");
            return;
        }
    };

    let mut success_build_dags = vec![];

    for (index, dag_data) in dags_data.into_iter().enumerate() {
        let Some(sched_type) = get_configured_scheduler_type(&dag_data) else {
            log::error!("DAG file {index}: no sink with a relative deadline");
            continue;
        };
        match build_dag(dag_data, sched_type).await {
            Ok(dag) => {
                log::info!("DAG#{} from DAG file {index}: {sched_type:?}", dag.get_id());
                #[cfg(feature = "perf_report")]
                awkernel_async_lib::task::perf::report::set_dag_label(
                    dag.get_id(),
                    &alloc::format!("file={index}"),
                );
                success_build_dags.push(dag);
            }
            Err(e) => {
                log::error!("Failed to build DAG: {e}");
            }
        }
    }

    if success_build_dags.is_empty() {
        log::error!("Failed to build DAG");
        return;
    }

    match finish_create_dags(&success_build_dags).await {
        Ok(_) => {
            log::info!("DAGs created successfully.");
        }
        Err(errors) => {
            log::error!("Failed to create DAGs");
            for error in errors {
                log::error!("- {error}");
            }
        }
    }
}
