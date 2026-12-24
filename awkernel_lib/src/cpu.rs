use crate::arch::ArchImpl;
use core::{
    sync::atomic::{AtomicU8, AtomicUsize, Ordering},
    time::Duration,
};

pub const NUM_MAX_CPU: usize = 512;

/// Number of 64-bit words needed to represent a set of `NUM_MAX_CPU` CPUs.
pub const CPU_SET_WORDS: usize = NUM_MAX_CPU / 64;

static NUM_CPU: AtomicUsize = AtomicUsize::new(0);

/// A set of CPU cores, represented as a bitmask supporting up to `NUM_MAX_CPU`
/// CPUs. This is the affinity mask type of the `affinity_btree_queue` crate,
/// so schedulers can pass it to the run queue without conversion. All
/// constructors are `const fn`; build sets with the chainable builder, e.g.
/// `CpuSet::empty().with(1).with(2)`.
pub type CpuSet = affinity_btree_queue::CpuMask<CPU_SET_WORDS>;

/// Return a new set keeping only the worker CPUs (`1..num_cpus`) of `set`.
/// CPU 0 is the primary core and is always excluded.
pub const fn masked_workers(set: CpuSet, num_cpus: usize) -> CpuSet {
    set.masked_below(num_cpus).without(0)
}

/// Return the set of all worker CPUs (`1..num_cpus`).
pub const fn all_workers(num_cpus: usize) -> CpuSet {
    masked_workers(CpuSet::all(), num_cpus)
}

#[cfg(feature = "std")]
mod sleep_cpu_std;

#[cfg(feature = "std")]
use sleep_cpu_std::SleepCpuStd as SleepCpuImpl;

#[cfg(not(feature = "std"))]
mod sleep_cpu_no_std;

#[cfg(not(feature = "std"))]
use sleep_cpu_no_std::SleepCpuNoStd as SleepCpuImpl;

static SLEEP_CPU_IMPL: SleepCpuImpl = SleepCpuImpl;

pub trait CPU {
    /// CPU ID returns the ID of the CPU.
    /// The ID is unique for each CPU and starts from 0 to `num_cpu() - 1`.
    fn cpu_id() -> usize;

    /// Raw CPU ID returns the ID of the CPU without any modification.
    fn raw_cpu_id() -> usize;
}

#[inline(always)]
pub fn cpu_id() -> usize {
    ArchImpl::cpu_id()
}

#[inline(always)]
pub fn raw_cpu_id() -> usize {
    ArchImpl::raw_cpu_id()
}

/// # Safety
///
/// This function must be called during the kernel initialization.
pub unsafe fn set_num_cpu(num_cpu: usize) {
    NUM_CPU.store(num_cpu, Ordering::Relaxed);
}

#[inline(always)]
pub fn num_cpu() -> usize {
    NUM_CPU.load(Ordering::Relaxed)
}

/// The kind of a core on a hybrid processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreKind {
    Performance,
    Efficiency,
}

const CORE_KIND_UNKNOWN: u8 = 0;
const CORE_KIND_PERFORMANCE: u8 = 1;
const CORE_KIND_EFFICIENCY: u8 = 2;

static CORE_KINDS: [AtomicU8; NUM_MAX_CPU] =
    [const { AtomicU8::new(CORE_KIND_UNKNOWN) }; NUM_MAX_CPU];

/// Record which kind of core the calling CPU is, for [`core_kind`]. Each CPU
/// calls it once while booting: only the CPU itself can read its kind.
pub fn record_core_kind() {
    #[cfg(all(target_arch = "x86_64", feature = "x86"))]
    if let Some(core_type) =
        crate::arch::x86_64::cpuid::core_type::try_read().and_then(|info| info.core_type())
    {
        let kind = if core_type.is_ecore() {
            CORE_KIND_EFFICIENCY
        } else {
            CORE_KIND_PERFORMANCE
        };
        if let Some(slot) = CORE_KINDS.get(cpu_id()) {
            slot.store(kind, Ordering::Relaxed);
        }
    }
}

/// The kind of core `cpu_id` is; `None` if the processor does not tell (not
/// hybrid, or not x86) or the CPU has not called [`record_core_kind`].
pub fn core_kind(cpu_id: usize) -> Option<CoreKind> {
    match CORE_KINDS.get(cpu_id)?.load(Ordering::Relaxed) {
        CORE_KIND_PERFORMANCE => Some(CoreKind::Performance),
        CORE_KIND_EFFICIENCY => Some(CoreKind::Efficiency),
        _ => None,
    }
}

/// Verify the CPU count invariant during kernel initialization.
///
/// Awkernel reserves CPU 0 as the primary core and runs tasks on the worker
/// cores `1..num_cpu()`, so it requires at least two CPUs: with a single CPU
/// there is no worker core and no task can ever be scheduled. This panics if
/// the invariant does not hold, making `num_cpu() >= 2` a guarantee for the
/// rest of the kernel.
///
/// Must be called on the primary CPU after [`set_num_cpu`].
pub fn sanity_check() {
    let n = num_cpu();
    assert!(
        n >= 2,
        "Awkernel requires at least 2 CPUs (primary core 0 plus at least one worker core), but num_cpu() = {n}"
    );
    log::info!("cpu: {n} CPUs available ({} worker cores).", n - 1);
}

pub trait SleepCpu {
    /// Sleep current CPU.
    fn sleep(&self, timeout: Option<Duration>);

    /// Wake up the CPU.
    ///
    /// If the CPU is already awake, return `false`.
    /// Otherwise, return `true`.
    fn wake_up(cpu_id: usize) -> bool;
}

/// Sleep the current CPU.
#[inline(always)]
pub fn sleep_cpu(timeout: Option<Duration>) {
    SLEEP_CPU_IMPL.sleep(timeout);
}

/// Wake up the CPU with the given `cpu_id`.
///
/// If the CPU is already awake, return `false`.
/// Otherwise, return `true`.
#[inline(always)]
pub fn wake_cpu(cpu_id: usize) -> bool {
    SleepCpuImpl::wake_up(cpu_id)
}

/// Make the calling CPU look at the run queues once more before it sleeps
/// (see `sleep_cpu_no_std::skip_sleep`). [`wake_cpu`] cannot do this: it
/// ignores the calling CPU. Interrupts must be disabled. No effect on `std`.
pub fn skip_sleep() {
    #[cfg(not(feature = "std"))]
    sleep_cpu_no_std::skip_sleep();
}

/// Why the calling CPU last left its sleep, if only the idle safety net
/// ended it. Reading it clears it. Always [`NetWake::None`] on `std`.
pub fn take_net_wake() -> NetWake {
    #[cfg(not(feature = "std"))]
    {
        sleep_cpu_no_std::take_net_wake()
    }
    #[cfg(feature = "std")]
    {
        NetWake::None
    }
}

/// What the idle safety net (the `IdleWakeup` timer) did for a sleep that
/// just ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetWake {
    /// Something else ended the sleep, or the CPU did not sleep.
    None,
    /// Nobody had asked this CPU to wake up.
    NotRequested,
    /// The CPU had been asked to wake up but was still asleep.
    RequestLost,
}

/// Initialize sleep.
/// After calling this, `sleep_cpu()` and `wake_cpu()` will be available.
///
/// # Safety
///
/// This function must be called once during kernel initialization.
pub unsafe fn init_sleep() {
    #[cfg(not(feature = "std"))]
    sleep_cpu_no_std::init();
}

/// Wait until `init_sleep()` is called.
pub fn wait_init_sleep() {
    #[cfg(not(feature = "std"))]
    sleep_cpu_no_std::wait_init();
}

/// Make `cpu_id` idle by polling instead of halting (see
/// `sleep_cpu_no_std::set_idle_poll`). No effect on `std`.
pub fn set_idle_poll(cpu_id: usize, enable: bool) {
    #[cfg(not(feature = "std"))]
    sleep_cpu_no_std::set_idle_poll(cpu_id, enable);
    #[cfg(feature = "std")]
    let _ = (cpu_id, enable);
}

/// Whether this build runs under a hypervisor (x86_64: KVM paravirt or the
/// CPUID hypervisor bit). Always `false` elsewhere.
pub fn is_virtualized() -> bool {
    #[cfg(all(not(feature = "std"), target_arch = "x86_64"))]
    {
        sleep_cpu_no_std::is_virtualized()
    }
    #[cfg(not(all(not(feature = "std"), target_arch = "x86_64")))]
    {
        false
    }
}

/// Only the x86 preemption IPI needs it (`interrupt::handle_preemption`);
/// every other handler path ends in `reset_wakeup_timer`, which notes it.
#[cfg(all(not(feature = "std"), feature = "x86"))]
pub(crate) fn note_interrupt() {
    sleep_cpu_no_std::note_interrupt();
}

#[allow(dead_code)] // temporary for RV64
#[cfg(not(feature = "std"))]
pub(crate) fn reset_wakeup_timer() {
    sleep_cpu_no_std::reset_wakeup_timer();
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    /// Collect the CPUs contained in `set`, in ascending order.
    fn cpus(set: CpuSet) -> Vec<usize> {
        set.iter().collect()
    }

    #[test]
    fn all_workers_excludes_cpu0_and_sizes() {
        // Only CPU 0 exists, so there is no worker core.
        assert!(all_workers(1).is_empty());

        assert_eq!(cpus(all_workers(2)), [1]);
        assert_eq!(cpus(all_workers(4)), [1, 2, 3]);

        // Word boundary: num_cpus 64 keeps CPUs 1..=63 (CPU 0 dropped).
        let w64 = all_workers(64);
        assert_eq!(cpus(w64), (1..64).collect::<Vec<_>>());

        // num_cpus 65 spills one bit (CPU 64) into the second word.
        let w65 = all_workers(65);
        assert_eq!(cpus(w65), (1..65).collect::<Vec<_>>());

        // Two full words minus CPU 0.
        let w128 = all_workers(128);
        assert_eq!(cpus(w128), (1..128).collect::<Vec<_>>());

        // CPU 0 is never a worker, at any size.
        for n in [1, 2, 4, 64, 65, 128] {
            assert!(!all_workers(n).contains(0), "num_cpus={n}");
        }
    }

    #[test]
    fn all_workers_iter_is_ascending_across_words() {
        // The 63 -> 64 transition crosses the first word boundary.
        let v = cpus(all_workers(65));
        assert_eq!(v.first(), Some(&1));
        assert_eq!(v.last(), Some(&64));
        assert!(
            v.windows(2).all(|w| w[0] < w[1]),
            "must be strictly ascending"
        );
    }

    #[test]
    fn masked_workers_normalizes() {
        // CPU 0 is stripped even when explicitly present.
        let s = CpuSet::empty().with(0).with(1).with(2);
        assert_eq!(cpus(masked_workers(s, 4)), [1, 2]);

        // Out-of-range CPUs are trimmed.
        let s = CpuSet::empty().with(1).with(100);
        assert_eq!(cpus(masked_workers(s, 4)), [1]);

        // Around a word boundary: with num_cpus=65, valid CPUs are 0..=64,
        // so CPU 65 is out of range and dropped.
        let s = CpuSet::empty().with(64).with(65);
        assert_eq!(cpus(masked_workers(s, 65)), [64]);
    }

    #[test]
    fn masked_workers_is_idempotent_on_valid_sets() {
        // An already-normalized set is a fixed point. This is the invariant
        // `edf::wake_task` relies on (`masked_workers(s, n) != s`
        // is false for a valid set).
        let s = all_workers(64);
        assert_eq!(masked_workers(s, 64), s);

        let s = CpuSet::empty().with(1).with(2);
        assert_eq!(masked_workers(s, 4), s);
    }
}
