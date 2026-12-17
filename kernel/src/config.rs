#[cfg(not(feature = "std"))]
pub use crate::arch::config::*;

/// Backup Heap size is 64 MiB
#[allow(dead_code)]
pub const BACKUP_HEAP_SIZE: usize = 64 * 1024 * 1024;

/// Seconds after boot at which the perf report starts recording
/// (`perf_report`; see `awkernel_async_lib::task::perf::report`). Set at build
/// time with `AWKERNEL_PERF_DELAY_SECS=<n>`.
#[allow(dead_code)]
pub const PERF_REPORT_DELAY_SECS: u64 = env_u64_or(option_env!("AWKERNEL_PERF_DELAY_SECS"), 3);

/// Length of the perf report's recording window in seconds. After it, the
/// primary CPU prints the report and reboots (`perf_report`). Set at build
/// time with `AWKERNEL_PERF_SECS=<n>`.
#[allow(dead_code)]
pub const PERF_REPORT_SECS: u64 = env_u64_or(option_env!("AWKERNEL_PERF_SECS"), 30);

/// Upper bound on the number of CPUs brought up (primary included), set at
/// build time with `AWKERNEL_MAX_CPUS=<n>`; 0 (the default) brings up every
/// CPU (`None`). The APs with the lowest local APIC IDs are kept, which on Intel
/// hybrid CPUs are the P-cores.
#[allow(dead_code)]
pub const MAX_CPUS: Option<usize> = match env_u64_or(option_env!("AWKERNEL_MAX_CPUS"), 0) {
    0 => None,
    n => Some(n as usize),
};

const _: () = assert!(
    !matches!(MAX_CPUS, Some(1)),
    "AWKERNEL_MAX_CPUS must be 0 (no limit) or at least 2: the primary CPU runs no task"
);

/// Build-time override for a numeric setting: `value` parsed as a decimal
/// `u64`, or `default` if it is unset. A malformed value fails the build.
#[allow(dead_code)]
const fn env_u64_or(value: Option<&str>, default: u64) -> u64 {
    let Some(value) = value else {
        return default;
    };
    let bytes = value.as_bytes();
    assert!(!bytes.is_empty(), "empty numeric build-time setting");
    let mut result: u64 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let digit = bytes[i];
        assert!(
            digit.is_ascii_digit(),
            "non-decimal numeric build-time setting"
        );
        result = match result.checked_mul(10) {
            Some(v) => match v.checked_add((digit - b'0') as u64) {
                Some(v) => v,
                None => panic!("numeric build-time setting overflows u64"),
            },
            None => panic!("numeric build-time setting overflows u64"),
        };
        i += 1;
    }
    result
}

#[cfg(test)]
#[allow(dead_code)]
pub const HEAP_START: usize = 0;

/// Initialize the architecture specific configuration.
///
/// # Safety
///
/// This function must be called before at the beginning of the kernel.
pub unsafe fn init() {
    #[cfg(all(feature = "x86", not(feature = "linux")))]
    {
        awkernel_lib::config::set_stack_size(STACK_SIZE);
        awkernel_lib::config::set_stack_start(STACK_START);
    }
}
