//! # Awkernel
//!
//! Awkernel is a safe and realtime operating system.
//! It can execute async/await applications in kernel space safely.

#![cfg_attr(feature = "x86", feature(abi_x86_interrupt))]
#![allow(unused_features)]
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

use alloc::boxed::Box;
use awkernel_async_lib::{
    scheduler::{wake_task, SchedulerType},
    task::{self, TaskResult},
};
use core::{
    fmt::Debug,
    future::Future,
    pin::Pin,
    sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering},
};
use kernel_info::KernelInfo;

mod arch;
mod config;
mod kernel_info;

#[cfg(not(feature = "std"))]
mod nostd;

pub use awkernel_macros::main;

/// Signature of the symbol defined by `#[awkernel::main]`.
pub type UserMain = fn() -> Pin<Box<dyn Future<Output = TaskResult> + Send>>;

extern "Rust" {
    fn __awkernel_user_main() -> Pin<Box<dyn Future<Output = TaskResult> + Send>>;
}

// Fails to compile if the extern declaration drifts from `UserMain`.
const _: UserMain = || unsafe { __awkernel_user_main() };

static PRIMARY_READY: AtomicBool = AtomicBool::new(false);
static NUM_FREQ_PINNED: AtomicUsize = AtomicUsize::new(0);
static NUM_READY_WORKER: AtomicU16 = AtomicU16::new(0);
#[cfg(all(feature = "period-index-propagation", not(feature = "perf_report")))]
const PERF_PRINT_INTERVAL_SECS: u64 = 30;

/// `main` function is called from each CPU.
/// `kernel_info.cpu_id` represents the CPU identifier.
/// The primary CPU's identifier is 0.
///
/// `Info` of `KernelInfo<Info>` represents architecture specific information.
fn main<Info: Debug>(kernel_info: KernelInfo<Info>) {
    #[cfg(feature = "perf")]
    awkernel_async_lib::task::perf::start_kernel();

    log::info!("CPU#{} is starting.", kernel_info.cpu_id);

    if kernel_info.cpu_id == 0 {
        // Primary CPU.

        #[cfg(feature = "std")]
        if make_stdin_nonblocking().is_err() {
            log::warn!("failed to make stdin non-blocking.");
        }

        unsafe { awkernel_lib::cpu::set_num_cpu(kernel_info.num_cpu) };

        let pin_result = pin_cpu_frequency(kernel_info.cpu_id);

        #[cfg(not(feature = "std"))]
        init_interrupt();

        awkernel_lib::sanity::check();

        // Userland.
        task::spawn(
            "main".into(),
            unsafe { __awkernel_user_main() },
            SchedulerType::system_main(),
        );

        PRIMARY_READY.store(true, Ordering::SeqCst);

        // Wait until every CPU (including SMT siblings sharing a core with CPU#0)
        // has pinned its frequency before measuring or calibrating.
        NUM_FREQ_PINNED.fetch_add(1, Ordering::Release);
        while NUM_FREQ_PINNED.load(Ordering::Acquire) < kernel_info.num_cpu {
            awkernel_lib::delay::wait_microsec(10);
        }
        measure_and_calibrate_cpu(kernel_info.cpu_id, pin_result);

        // Wait until all other CPUs have incremented NUM_CPU
        while NUM_READY_WORKER.load(Ordering::SeqCst) < (kernel_info.num_cpu - 1) as u16 {
            awkernel_lib::delay::wait_microsec(10);
        }

        // Enable awkernel_lib::cpu::sleep_cpu() and awkernel_lib::cpu::wakeup_cpu().
        unsafe { awkernel_lib::cpu::init_sleep() };

        #[cfg(all(feature = "period-index-propagation", not(feature = "perf_report")))]
        let mut last_print = awkernel_lib::time::Instant::now();

        #[cfg(feature = "perf_report")]
        let mut report_window = PerfReportWindow::new();

        loop {
            #[cfg(feature = "perf_report")]
            report_window.poll();

            #[cfg(all(feature = "period-index-propagation", not(feature = "perf_report")))]
            if last_print.elapsed().as_secs() >= PERF_PRINT_INTERVAL_SECS {
                awkernel_async_lib::task::perf::print_timestamp_table();

                last_print = awkernel_lib::time::Instant::now();
            }
            // handle IRQs
            {
                let _irq_enable = awkernel_lib::interrupt::InterruptEnable::new();
            }

            let dur = wake_task(); // Wake executable tasks periodically.

            #[cfg(feature = "perf_report")]
            let dur = report_window.max_sleep(dur);

            // Wake up other CPUs if there are any tasks to run. This runs before
            // the sleep, because `wake_cpu(0)` on CPU 0 does nothing, so a task
            // that `wake_task()` enqueued gets no other notification.
            awkernel_async_lib::task::wake_workers();

            #[cfg(feature = "std")]
            {
                let dur = dur.unwrap_or(core::time::Duration::from_secs(1));
                awkernel_lib::select::wait(dur);
            }

            #[cfg(feature = "perf")]
            awkernel_async_lib::task::perf::start_idle();

            #[cfg(not(feature = "std"))]
            {
                let dur = dur.unwrap_or(core::time::Duration::from_secs(1));
                let us = dur.as_micros();

                if awkernel_lib::timer::is_timer_enabled() && us > 1000 {
                    let _int_guard = awkernel_lib::interrupt::InterruptGuard::new();
                    awkernel_lib::cpu::sleep_cpu(Some(dur));
                } else {
                    let _irq_enable = awkernel_lib::interrupt::InterruptEnable::new();
                    awkernel_lib::delay::wait_microsec(10);
                }
            }

            #[cfg(feature = "perf")]
            awkernel_async_lib::task::perf::start_kernel();
        }
    }

    // Non-primary CPUs.
    while !PRIMARY_READY.load(Ordering::SeqCst) {
        awkernel_lib::delay::wait_microsec(10);
    }

    let pin_result = pin_cpu_frequency(kernel_info.cpu_id);
    NUM_FREQ_PINNED.fetch_add(1, Ordering::Release);
    while NUM_FREQ_PINNED.load(Ordering::Acquire) < awkernel_lib::cpu::num_cpu() {
        awkernel_lib::delay::wait_microsec(10);
    }
    measure_and_calibrate_cpu(kernel_info.cpu_id, pin_result);

    #[cfg(not(feature = "std"))]
    {
        awkernel_lib::interrupt::enable_irq(config::PREEMPT_IRQ);
        awkernel_lib::interrupt::enable_irq(config::WAKEUP_IRQ);

        if let Some(irq) = awkernel_lib::timer::irq_id() {
            awkernel_lib::interrupt::enable_irq(irq);
        }
    }

    NUM_READY_WORKER.fetch_add(1, Ordering::Relaxed);

    awkernel_lib::cpu::wait_init_sleep();

    unsafe { task::run() }; // Execute tasks.
}

#[cfg(feature = "std")]
fn make_stdin_nonblocking() -> std::io::Result<()> {
    use std::os::fd::AsRawFd;

    let stdin = std::io::stdin();
    let fd = stdin.as_raw_fd();

    awkernel_lib::file_control::set_nonblocking(fd)
}

#[cfg(not(feature = "std"))]
fn init_interrupt() {
    awkernel_lib::interrupt::set_preempt_irq(
        config::PREEMPT_IRQ,
        awkernel_async_lib::task::preemption,
        awkernel_async_lib::task::voluntary_preemption,
    );

    // IRQ for wakeup CPUs.
    awkernel_lib::interrupt::set_wakeup_irq(config::WAKEUP_IRQ);
    awkernel_lib::interrupt::enable_irq(config::WAKEUP_IRQ);
}

#[cfg(all(feature = "fix_freq", target_arch = "x86_64", not(feature = "std")))]
struct PinResult(
    Result<awkernel_lib::arch::x86_64::hwp::HwpLevels, awkernel_lib::arch::x86_64::hwp::HwpError>,
);
#[cfg(not(all(feature = "fix_freq", target_arch = "x86_64", not(feature = "std"))))]
struct PinResult;

/// Pin how fast this CPU executes before frequency measurement and calibration:
/// 1. DVFS (`dvfs`): the per-CPU initialization, which requests the minimum
///    frequency.
/// 2. `fix_freq`: pin the CPU to its own HWP Guaranteed Performance. This
///    runs after DVFS so the pin is the final frequency request.
fn pin_cpu_frequency(cpu_id: usize) -> PinResult {
    #[cfg(all(feature = "dvfs", not(feature = "std")))]
    match unsafe { awkernel_lib::dvfs::cpu_init(cpu_id) } {
        Ok(_) => log::info!("CPU#{cpu_id} Successfully initialized DVFS"),
        Err(e) => log::warn!("CPU#{cpu_id} Failed to initialize DVFS: {e:?}"),
    }

    #[cfg(not(all(feature = "dvfs", not(feature = "std"))))]
    let _ = cpu_id;

    #[cfg(all(feature = "fix_freq", target_arch = "x86_64", not(feature = "std")))]
    {
        PinResult(awkernel_lib::arch::x86_64::hwp::pin_to_guaranteed())
    }
    #[cfg(not(all(feature = "fix_freq", target_arch = "x86_64", not(feature = "std"))))]
    {
        PinResult
    }
}

/// Measure the settled frequency and calibrate `busy_work` at the final
/// frequency. Runs after every CPU (including SMT siblings) has pinned HWP.
fn measure_and_calibrate_cpu(cpu_id: usize, pin_result: PinResult) {
    #[cfg(all(feature = "fix_freq", target_arch = "x86_64", not(feature = "std")))]
    {
        use awkernel_lib::arch::x86_64::dvfs;

        match pin_result.0 {
            Ok(levels) => {
                // HWP transitions take tens of microseconds; settle before measuring.
                awkernel_lib::delay::wait_millisec(1);
                let mhz = dvfs::measure_freq_hz(10_000).map_or(0, |hz| hz / 1_000_000);
                log::info!(
                    "fix_freq: CPU#{cpu_id} pinned to HWP guaranteed={} (lowest={}, highest={}), measured {mhz} MHz",
                    levels.guaranteed,
                    levels.lowest,
                    levels.highest,
                );
            }
            Err(e) => log::warn!("fix_freq: CPU#{cpu_id} frequency not pinned: {e:?}"),
        }
    }

    #[cfg(not(all(feature = "fix_freq", target_arch = "x86_64", not(feature = "std"))))]
    let _ = pin_result;

    // `busy_work` needs 64-bit atomics (not on rv32).
    #[cfg(not(target_has_atomic = "64"))]
    let _ = cpu_id;
    #[cfg(target_has_atomic = "64")]
    match awkernel_lib::busy_work::calibrate_current_cpu() {
        Some(per_ms) => {
            log::info!("busy_work: CPU#{cpu_id} calibrated at {per_ms} iterations/ms");
            // Which hardware thread this is (the x86 APIC ID): SMT siblings
            // share it but for the lowest bit.
            log::info!(
                "cpu: CPU#{cpu_id} raw CPU ID {}",
                awkernel_lib::cpu::raw_cpu_id()
            );
        }
        None => log::warn!("busy_work: CPU#{cpu_id} could not be calibrated"),
    }
}

/// The window of the perf report (`perf_report`): the primary CPU starts
/// recording `config::PERF_REPORT_DELAY_SECS` after boot, stops after
/// `config::PERF_REPORT_SECS`, prints the report with the perf print
/// functions, and reboots the machine (x86_64), so that a real machine
/// without shell input returns to its own OS by itself.
#[cfg(feature = "perf_report")]
struct PerfReportWindow {
    /// 0: waiting, 1: recording, 2: printed.
    phase: u8,
}

#[cfg(feature = "perf_report")]
impl PerfReportWindow {
    /// The longest sleep of the primary CPU while the window is not printed
    /// yet, so that the window opens and closes on time.
    const MAX_SLEEP: core::time::Duration = core::time::Duration::from_millis(100);

    const fn new() -> Self {
        Self { phase: 0 }
    }

    fn max_sleep(&self, dur: Option<core::time::Duration>) -> Option<core::time::Duration> {
        if self.phase >= 2 {
            return dur;
        }
        Some(dur.map_or(Self::MAX_SLEEP, |dur| dur.min(Self::MAX_SLEEP)))
    }

    fn poll(&mut self) {
        use awkernel_async_lib::task::perf::report;

        let now_us = awkernel_lib::delay::uptime();
        let start_us = config::PERF_REPORT_DELAY_SECS.saturating_mul(1_000_000);
        let end_us = start_us.saturating_add(config::PERF_REPORT_SECS.saturating_mul(1_000_000));

        match self.phase {
            0 if now_us >= start_us => {
                log::info!(
                    "perf report: recording for {} seconds.",
                    config::PERF_REPORT_SECS
                );
                report::start();
                self.phase = 1;
            }
            1 if now_us >= end_us => {
                report::stop();
                report::print();
                self.phase = 2;

                #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
                {
                    // Let the UART send the last bytes of its FIFO.
                    awkernel_lib::delay::wait_millisec(1000);
                    awkernel_lib::arch::x86_64::power::reboot();
                }
            }
            _ => (),
        }
    }
}
