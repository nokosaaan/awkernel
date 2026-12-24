use super::{NetWake, SleepCpu, NUM_MAX_CPU};
use array_macro::array;
use core::{
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    time::Duration,
};

/// CPU sleep/wakeup states
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SleepTag {
    Active = 0,   // CPU is running or just woke up
    Waiting = 1,  // CPU is halted waiting for wakeup
    Waking = 2,   // Wake-up pending or in progress
    Continue = 3, // Continue activity
}

/// Ready flag for initialization
static READY: AtomicBool = AtomicBool::new(false);

/// Per-CPU sleep state tag
static CPU_SLEEP_TAG: [AtomicU32; NUM_MAX_CPU] =
    array![_ => AtomicU32::new(SleepTag::Active as u32); NUM_MAX_CPU];

/// Per-CPU: idle by polling instead of `hlt` (see [`set_idle_poll`]).
static IDLE_POLL: [AtomicBool; NUM_MAX_CPU] = array![_ => AtomicBool::new(false); NUM_MAX_CPU];

/// Per-CPU count of interrupt handler runs ([`note_interrupt`]). A polling
/// CPU leaves its idle loop when this changes, as `hlt` returns on any
/// interrupt.
static IRQ_EPOCH: [AtomicU64; NUM_MAX_CPU] = array![_ => AtomicU64::new(0); NUM_MAX_CPU];

/// Per-CPU: the sleep tag [`TimerRequestId::IdleWakeup`] found when it fired
/// during the current sleep, or [`NET_NOT_FIRED`]. Used only by the CPU
/// itself.
///
/// [`TimerRequestId::IdleWakeup`]: crate::timer::TimerRequestId::IdleWakeup
static NET_FIRED: [AtomicU32; NUM_MAX_CPU] =
    array![_ => AtomicU32::new(NET_NOT_FIRED); NUM_MAX_CPU];
const NET_NOT_FIRED: u32 = u32::MAX;

/// Per-CPU: a [`NetWake`] for the last sleep. Used only by the CPU itself.
static NET_WAKE: [AtomicU32; NUM_MAX_CPU] =
    array![_ => AtomicU32::new(NetWake::None as u32); NUM_MAX_CPU];

/// What the safety net did for a sleep that ended with the tag at
/// `tag_at_end`, given the tag it found when it fired.
fn classify_net_wake(tag_at_fire: u32, tag_at_end: u32) -> NetWake {
    if tag_at_fire == SleepTag::Waking as u32 {
        NetWake::RequestLost
    } else if tag_at_fire == SleepTag::Waiting as u32 && tag_at_end == SleepTag::Waiting as u32 {
        NetWake::NotRequested
    } else {
        NetWake::None
    }
}

/// See [`super::take_net_wake`].
pub fn take_net_wake() -> NetWake {
    let cpu_id = super::cpu_id();
    match NET_WAKE[cpu_id].swap(NetWake::None as u32, Ordering::Relaxed) {
        x if x == NetWake::None as u32 => NetWake::None,
        // Somebody asked for this CPU since it woke up: it would have looked
        // at the queues without the net, too.
        _ if CPU_SLEEP_TAG[cpu_id].load(Ordering::Relaxed) == SleepTag::Continue as u32 => {
            NetWake::None
        }
        x if x == NetWake::RequestLost as u32 => NetWake::RequestLost,
        _ => NetWake::NotRequested,
    }
}

/// Make the calling CPU's current or next [`SleepCpu::sleep`] return at
/// once, so its run loop looks at the queues again. For interrupt handlers
/// that change what an idle CPU may run: an interrupt that arrives between
/// the run loop's last look and `hlt` would otherwise leave nothing behind,
/// and the CPU would halt.
///
/// If the CPU is already past `sleep`'s last check of the tag, only the
/// next interrupt ends the `hlt`, so the safety-net timer is armed here
/// (not every interrupt path ends in [`reset_wakeup_timer`]).
///
/// Interrupts must be disabled, or be an interrupt handler's.
pub fn skip_sleep() {
    let cpu_id = super::cpu_id();
    let Some(tag) = CPU_SLEEP_TAG.get(cpu_id) else {
        return;
    };
    let mark = |from: SleepTag, to: SleepTag| {
        tag.compare_exchange(from as u32, to as u32, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    };
    // Only this CPU moves the tag between `Active` and `Waiting`, and it is
    // here now. If both fail, a wake-up is already pending.
    if mark(SleepTag::Active, SleepTag::Continue) {
        return;
    }
    mark(SleepTag::Waiting, SleepTag::Waking);
    if !idle_poll(cpu_id) && tag.load(Ordering::Relaxed) == SleepTag::Waking as u32 {
        crate::timer::request_at(
            crate::timer::TimerRequestId::IdleWakeup,
            crate::time::Instant::now() + wakeup_interval(),
        );
    }
}

/// Make `cpu_id` idle by polling (`true`) or by `hlt` (`false`, the default).
///
/// A polling CPU spins in [`SleepCpu::sleep`] until it is woken, an interrupt
/// handler runs on it, or the timeout passes, so it starts running again
/// without the wake-up from `hlt` (and C1E's slower exit, if the firmware
/// enables it). Waking it needs no IPI: [`SleepCpu::wake_up`] only changes
/// its sleep tag, which the CPU polls. Its idle-wakeup safety net
/// (`wakeup_interval()` timer) is not armed either: it only exists to recover
/// an IPI lost while the CPU halts.
///
/// The cost is a CPU that never halts: on a virtual machine every polling
/// vCPU keeps a host thread busy (see `wakeup_interval`'s history, #657).
pub fn set_idle_poll(cpu_id: usize, enable: bool) {
    if let Some(flag) = IDLE_POLL.get(cpu_id) {
        flag.store(enable, Ordering::Release);
    }
}

#[inline(always)]
fn idle_poll(cpu_id: usize) -> bool {
    IDLE_POLL
        .get(cpu_id)
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Record that an interrupt handler ran on this CPU (see [`IRQ_EPOCH`]).
#[inline(always)]
pub fn note_interrupt() {
    if let Some(epoch) = IRQ_EPOCH.get(super::cpu_id()) {
        epoch.fetch_add(1, Ordering::Relaxed);
    }
}

/// Spin until `cpu_id`'s sleep tag leaves `Waiting`, an interrupt handler
/// runs on it (its [`IRQ_EPOCH`] moves from `epoch`), or `timeout` from
/// `start` passes. Interrupts must be enabled.
fn poll_idle(cpu_id: usize, epoch: u64, start: crate::time::Instant, timeout: Option<&Duration>) {
    loop {
        if CPU_SLEEP_TAG[cpu_id].load(Ordering::Acquire) != SleepTag::Waiting as u32
            || IRQ_EPOCH[cpu_id].load(Ordering::Acquire) != epoch
        {
            return;
        }
        if timeout.is_some_and(|timeout| start.elapsed() >= *timeout) {
            return;
        }
        core::hint::spin_loop();
    }
}

struct ResetTimer;

impl Drop for ResetTimer {
    fn drop(&mut self) {
        // Only cancel *this* consumer's own request -- `crate::timer::disable()`
        // would also kill any other logical consumer's pending deadline
        // sharing the same per-core physical timer (see
        // `crate::timer::TimerRequestId`'s own doc).
        crate::timer::cancel(crate::timer::TimerRequestId::IdleWakeup);
    }
}

/// SleepCpu implementation using state-machine and edge-triggered IPI
pub(super) struct SleepCpuNoStd;

impl SleepCpu for SleepCpuNoStd {
    fn sleep(&self, timeout: Option<Duration>) {
        let start = crate::time::Instant::now();

        let _timer = if let Some(timeout) = timeout.as_ref() {
            crate::timer::request_at(crate::timer::TimerRequestId::IdleWakeup, start + *timeout);
            Some(ResetTimer)
        } else {
            None
        };

        // wait until init
        if !READY.load(Ordering::Relaxed) {
            crate::delay::wait_microsec(10);
            return;
        }

        let cpu_id = super::cpu_id();

        NET_WAKE[cpu_id].store(NetWake::None as u32, Ordering::Relaxed);
        NET_FIRED[cpu_id].store(NET_NOT_FIRED, Ordering::Relaxed);

        // if wake-up already pending, consume and return
        if CPU_SLEEP_TAG[cpu_id].load(Ordering::Relaxed) == SleepTag::Continue as u32 {
            CPU_SLEEP_TAG[cpu_id].store(SleepTag::Active as u32, Ordering::Release);
            return;
        }

        let poll = idle_poll(cpu_id);
        // Read before interrupts are enabled, so that a handler running from
        // here on ends the polling loop.
        let epoch = IRQ_EPOCH[cpu_id].load(Ordering::Acquire);

        {
            // enable interrupts and halt until IPI arrives
            let _int_enable = crate::interrupt::InterruptEnable::new();

            // mark waiting before halt
            match CPU_SLEEP_TAG[cpu_id].compare_exchange(
                SleepTag::Active as u32,
                SleepTag::Waiting as u32,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => (),
                Err(x) if x == SleepTag::Waking as u32 || x == SleepTag::Continue as u32 => {
                    CPU_SLEEP_TAG[cpu_id].store(SleepTag::Active as u32, Ordering::Release);
                    return;
                }
                _ => unreachable!(),
            }

            // Because x86 APIC timers are edge-triggered interrupts,
            // timer interrupts that occur during interrupt handlers (when interrupts are disabled)
            // will be lost.
            // Therefore, the timeout is checked here.
            if let Some(timeout) = timeout.as_ref() {
                let elapsed = start.elapsed();
                if *timeout > elapsed {
                    let dur = *timeout - elapsed;
                    if dur.as_micros() < 1000 {
                        CPU_SLEEP_TAG[cpu_id].store(SleepTag::Active as u32, Ordering::Release);
                        return;
                    }
                } else {
                    CPU_SLEEP_TAG[cpu_id].store(SleepTag::Active as u32, Ordering::Release);
                    return;
                }
            }

            // In case that there are any tasks to run,
            // wake up the primary CPU to wake me up.
            Self::wake_up(0);

            // check again
            match CPU_SLEEP_TAG[cpu_id].compare_exchange(
                SleepTag::Waking as u32,
                SleepTag::Active as u32,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(x) if x == SleepTag::Waiting as u32 => {
                    if poll {
                        poll_idle(cpu_id, epoch, start, timeout.as_ref());
                    } else {
                        crate::delay::wait_interrupt();
                    }
                }
                Err(_) => unreachable!(),
            }
        }

        // Rare Case:
        //   IPIs sent during interrupt handlers invoked here will be ignored because IPIs are edge-triggered.
        //   To notify it again, Awkernel setup a timer by `reset_wakeup_timer()` in interrupt handlers.

        // returned by IPI: set back to idle
        let tag = CPU_SLEEP_TAG[cpu_id].swap(SleepTag::Active as u32, Ordering::AcqRel);
        let net = classify_net_wake(NET_FIRED[cpu_id].load(Ordering::Relaxed), tag);
        NET_WAKE[cpu_id].store(net as u32, Ordering::Relaxed);
    }

    fn wake_up(cpu_id: usize) -> bool {
        // early exit if not ready or targeting self
        if !READY.load(Ordering::Acquire) {
            return false;
        }
        let my_id = crate::cpu::cpu_id();
        if my_id == cpu_id {
            return false;
        }

        // attempt state transitions until success or redundant
        loop {
            let tag = CPU_SLEEP_TAG[cpu_id].load(Ordering::Acquire);
            match tag {
                x if x == SleepTag::Active as u32 => {
                    // CPU not yet sleeping: schedule wake-up
                    if CPU_SLEEP_TAG[cpu_id]
                        .compare_exchange(
                            SleepTag::Active as u32,
                            SleepTag::Continue as u32,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return false;
                    }
                }
                x if x == SleepTag::Waiting as u32 => {
                    // CPU is halted: send IPI
                    if CPU_SLEEP_TAG[cpu_id]
                        .compare_exchange(
                            SleepTag::Waiting as u32,
                            SleepTag::Waking as u32,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        // A polling CPU sees the tag change by itself.
                        if !idle_poll(cpu_id) {
                            let irq = crate::interrupt::get_wakeup_irq();
                            // The error is not logged, because the logger can be the caller.
                            let _ = crate::interrupt::send_ipi(irq, cpu_id as u32);
                        }
                        return true;
                    }
                }
                x if x == SleepTag::Waking as u32 => {
                    // wake-up already pending
                    if !idle_poll(cpu_id) {
                        let irq = crate::interrupt::get_wakeup_irq();
                        let _ = crate::interrupt::send_ipi(irq, cpu_id as u32);
                    }
                    return false;
                }
                x if x == SleepTag::Continue as u32 => {
                    // already in continue state, no action needed
                    return false;
                }
                _ => {
                    unreachable!()
                }
            }
            // retry
            core::hint::spin_loop();
        }
    }
}

fn wakeup_interval() -> Duration {
    #[cfg(target_arch = "x86_64")]
    {
        if is_virtualized() {
            return Duration::from_millis(1);
        }
    }

    Duration::from_micros(100)
}

#[cfg(target_arch = "x86_64")]
pub(super) fn is_virtualized() -> bool {
    use core::arch::x86_64::__cpuid;

    if crate::arch::x86_64::kvm::pvclock::available()
        || crate::arch::x86_64::kvm::cpuid_features().is_some()
    {
        return true;
    }

    let cpuid = __cpuid(1);
    (cpuid.ecx & (1 << 31)) != 0
}

/// initialize
pub(super) unsafe fn init() {
    use alloc::boxed::Box;

    // This CPU's own idle-wakeup deadman: whenever it fires while the CPU is
    // still asleep, re-request another `wakeup_interval()` out. Registered
    // once per boot; the timer IRQ handler below dispatches to whichever
    // `TimerRequestId`(s) are actually due via the shared multiplexer, not
    // directly to this callback.
    //
    // Only while asleep: a worker sleeps with `sleep(None)`, which does not
    // cancel this request when it wakes up, so re-arming unconditionally kept
    // a timer interrupt every `wakeup_interval()` (100 us on hardware) going
    // on every worker for good -- including while it ran tasks, which made
    // the calibrated busy loop about 11% slower (2026-11-30, real machine).
    // `reset_wakeup_timer` arms it again whenever an interrupt handler runs
    // while the CPU sleeps.
    crate::timer::register_timer_callback(
        crate::timer::TimerRequestId::IdleWakeup,
        Box::new(|| {
            let cpu_id = super::cpu_id();
            if idle_poll(cpu_id) {
                return;
            }
            let state = CPU_SLEEP_TAG[cpu_id].load(Ordering::Relaxed);
            if state == SleepTag::Waiting as u32 || state == SleepTag::Waking as u32 {
                NET_FIRED[cpu_id].store(state, Ordering::Relaxed);
                crate::timer::request_at(
                    crate::timer::TimerRequestId::IdleWakeup,
                    crate::time::Instant::now() + wakeup_interval(),
                );
            }
        }),
    );

    // Set-up timer interrupt.
    if let Some(irq) = crate::timer::irq_id() {
        crate::interrupt::enable_irq(irq);

        let timer_callback = Box::new(|_irq| {
            crate::timer::handle_timer_fire();
        });

        if crate::interrupt::register_handler(irq, "local timer".into(), timer_callback).is_ok() {
            log::info!("A local timer has been initialized.");
        }
    }

    READY.store(true, Ordering::Release);
}

/// wait for init
pub(super) fn wait_init() {
    while !READY.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }
}

#[inline(always)]
pub fn reset_wakeup_timer() {
    let cpu_id = crate::cpu::cpu_id();

    // Called at the end of every interrupt handler run: also ends a polling
    // CPU's idle loop, as `hlt` would return. A polling CPU needs no
    // safety-net timer (see `set_idle_poll`).
    note_interrupt();
    if idle_poll(cpu_id) {
        return;
    }

    let state = CPU_SLEEP_TAG[cpu_id].load(Ordering::Relaxed);

    if state == SleepTag::Waiting as u32 || state == SleepTag::Waking as u32 {
        crate::timer::request_at(
            crate::timer::TimerRequestId::IdleWakeup,
            crate::time::Instant::now() + wakeup_interval(),
        );
    }
}
