use core::time::Duration;

#[cfg(feature = "seconds")]
pub(super) fn convert_duration(duration: u64) -> Duration {
    Duration::from_secs(duration)
}

#[cfg(feature = "milliseconds")]
pub(super) fn convert_duration(duration: u64) -> Duration {
    Duration::from_millis(duration)
}

#[cfg(feature = "microseconds")]
pub(super) fn convert_duration(duration: u64) -> Duration {
    Duration::from_micros(duration)
}

#[cfg(feature = "nanoseconds")]
pub(super) fn convert_duration(duration: u64) -> Duration {
    Duration::from_nanos(duration)
}

// default
#[cfg(not(any(
    feature = "seconds",
    feature = "milliseconds",
    feature = "microseconds",
    feature = "nanoseconds"
)))]
pub(super) fn convert_duration(duration: u64) -> Duration {
    Duration::from_millis(duration)
}

/// Execute for `duration` time units.
///
/// By default this performs a fixed amount of work, calibrated at boot to
/// take `duration` on the core (`awkernel_lib::busy_work`); unlike a
/// wall-clock wait, time spent preempted does not count toward it. With
/// `cpu_time_work`, it runs until the task has used `duration` of CPU time
/// (`awkernel_async_lib::task::cpu_time`), whatever the speed of the core.
#[cfg(any(
    feature = "seconds",
    feature = "milliseconds",
    feature = "microseconds",
    feature = "nanoseconds"
))]
pub(super) fn simulated_execution_time(duration: u64) {
    #[cfg(not(feature = "cpu_time_work"))]
    awkernel_lib::busy_work::spin_work(convert_duration(duration));
    #[cfg(feature = "cpu_time_work")]
    awkernel_async_lib::task::cpu_time::spin_cpu_time(convert_duration(duration));
}

/// Log how [`simulated_execution_time`] realizes the execution time of a node.
pub(super) fn log_execution_mode() {
    #[cfg(not(feature = "cpu_time_work"))]
    log::info!("rd_gen_to_dags: node execution = busy_work");
    #[cfg(feature = "cpu_time_work")]
    log::info!("rd_gen_to_dags: node execution = cpu_time_work");
}

// default
#[cfg(not(any(
    feature = "seconds",
    feature = "milliseconds",
    feature = "microseconds",
    feature = "nanoseconds"
)))]
pub(super) fn simulated_execution_time(duration: u64) -> u64 {
    duration
}
