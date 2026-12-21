#[cfg(not(feature = "std"))]
pub use crate::arch::config::*;

/// Backup Heap size is 64 MiB
#[allow(dead_code)]
pub const BACKUP_HEAP_SIZE: usize = 64 * 1024 * 1024;

/// Auto-reboot for a real machine without shell input: the perf report
/// window (`perf_report`) reboots it right after printing the report, and
/// `spawn_auto_reboot` reboots it `AUTO_REBOOT_SECS` after boot otherwise.
///
/// The one-shot PXE boot (`efibootmgr --bootnext`, or Windows `bcdedit /set
/// {fwbootmgr} bootsequence`) is consumed by the next boot, so a reboot
/// brings the machine back to its regular OS, reachable over ssh again for
/// the next trial (see `scripts/real_machine_trial.py`), with no Wake-on-LAN
/// or power button needed.
///
/// Set it to `false` for interactive QEMU/shell development, where an
/// unattended reboot would get in the way.
#[allow(dead_code)]
pub const AUTO_REBOOT_ENABLED: bool = true;

/// Seconds after boot at which `spawn_auto_reboot` reboots the machine: the
/// safety net for a build without the perf report, or a window that never
/// ends. The perf report itself reboots right after printing.
#[allow(dead_code)]
pub const AUTO_REBOOT_SECS: u64 = 50000;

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

/// Seconds after boot at which the perf report starts recording
/// (`perf_report`; see `awkernel_async_lib::task::perf::report`). Set at build
/// time with `AWKERNEL_PERF_DELAY_SECS=<n>`. The same default as the JSA
/// evaluation (eval/jsa-main).
#[allow(dead_code)]
pub const PERF_REPORT_DELAY_SECS: u64 = env_u64_or(option_env!("AWKERNEL_PERF_DELAY_SECS"), 3);

/// Length of the perf report's recording window in seconds. After it, the
/// primary CPU prints the report (with `perf_timeline`, the timeline too),
/// and reboots if `AUTO_REBOOT_ENABLED` (`perf_report`). Set at build time
/// with `AWKERNEL_PERF_SECS=<n>`. With `perf_timeline`, a long window can
/// fill the timeline's per-CPU buffers (`TRACE_DROPPED`) and takes long to
/// print over the serial line.
#[allow(dead_code)]
pub const PERF_REPORT_SECS: u64 = env_u64_or(option_env!("AWKERNEL_PERF_SECS"), 30);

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
