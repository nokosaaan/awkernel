//! This module is based on Tokio's `interval` utility:
//! https://github.com/tokio-rs/tokio/blob/master/tokio/src/time/interval.rs
//!
//! The original source code is licensed under the MIT license:
//! https://github.com/tokio-rs/tokio/blob/master/LICENSE
//!
//! The original copyright notice is as follows:
//!
//! MIT License
//!
//! Copyright (c) Tokio Contributors
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.

use crate::sleep_task::Sleep;
#[cfg(feature = "period-index-propagation")]
use crate::task::perf::{get_period_index, update_cycle_start_timestamp};
use alloc::boxed::Box;
use awkernel_lib::time::Instant;
use core::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};
use futures::Stream;
use futures::StreamExt;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[allow(unused)]
pub enum MissedTickBehavior {
    /// Ticks as fast as possible until caught up.
    ///
    /// This looks something like this:
    /// ```text
    /// Expected ticks: |     1     |     2     |     3     |     4     |     5     |     6     |
    /// Actual ticks:   | work -----|          delay          | work | work | work -| work -----|
    /// ```
    #[default]
    Burst,

    /// Ticks at the next available interval after the delay.
    ///
    /// This looks something like this:
    /// ```text
    /// Expected ticks: |     1     |     2     |     3     |     4     |     5     |     6     |
    /// Actual ticks:   | work -----|          delay          | work -----| work -----| work -----|
    /// ```
    Delay,

    /// Skips missed ticks and starts at the next tick.
    ///
    /// This looks something like this:
    /// ```text
    /// Expected ticks: |     1     |     2     |     3     |     4     |     5     |     6     |
    /// Actual ticks:   | work -----|          delay          | work ---| work -----| work -----|
    /// ```
    Skip,
}

/// Creates a new interval that ticks at the specified `period`.
/// The first tick completes immediately.
///
/// # Panics
/// Panics if `period` is zero.
///
/// # Example
///
/// ```ignore
/// extern crate alloc;
///
/// use crate::time_interval::interval;
/// use core::time::Duration;
///
/// let mut interval = interval(Duration::from_secs(1), 0);
/// let mut ticks = 0;
/// while ticks < 5 {
///     let tick_time = interval.tick().await;
///     println!("Tick at: {:?}", tick_time);
///     ticks += 1;
/// }
/// ```
///
pub(crate) fn interval(period: Duration, _dag_id: u32) -> Interval {
    assert!(!period.is_zero(), "`period` must be non-zero.");
    interval_at(Instant::now(), period, _dag_id)
}

pub(crate) fn interval_at(start: Instant, period: Duration, _dag_id: u32) -> Interval {
    assert!(!period.is_zero(), "`period` must be non-zero.");
    #[cfg(feature = "period-index-propagation")]
    {
        let index = get_period_index(_dag_id) as usize;
        // [start] cycle deviation index == 0 (basis of cycle deviation)
        update_cycle_start_timestamp(index, start.uptime().as_nanos() as u64, _dag_id);
    }
    Interval {
        delay: None,
        next_tick_target: start,
        period,
        period_nanos: period.as_nanos(),
        missed_tick_behavior: MissedTickBehavior::default(),
    }
}

pub struct Interval {
    next_tick_target: Instant,
    delay: Option<Pin<Box<Sleep>>>,
    period: Duration,
    period_nanos: u128,
    missed_tick_behavior: MissedTickBehavior,
}

impl Interval {
    pub(crate) fn next_tick_target(&self) -> Instant {
        self.next_tick_target
    }

    pub async fn tick(&mut self) -> Instant {
        self.next().await.unwrap()
    }

    /// Set the next tick target after the tick at `tick_time` fired at `now`.
    fn advance(&mut self, tick_time: Instant, now: Instant) {
        let period = self.period;
        // If a tick is missed, determine the target time for the next tick.
        self.next_tick_target = if now > tick_time {
            match self.missed_tick_behavior {
                MissedTickBehavior::Burst => tick_time + period,
                MissedTickBehavior::Delay => now + period,
                MissedTickBehavior::Skip => {
                    let ticks_missed = (now.saturating_duration_since(tick_time).as_nanos()
                        / self.period_nanos) as u32;
                    tick_time + period * (ticks_missed + 1)
                }
            }
        } else {
            tick_time + period
        };
    }
}

impl Stream for Interval {
    type Item = Instant;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let tick_time = self.next_tick_target;

        if self.delay.is_none() {
            let now = Instant::now();
            // The tick is already due: return it now. A `Sleep` always
            // returns `Pending` on its first poll and is woken later through
            // the primary CPU's sleep queue (`scheduler::sleep_task`), even
            // for a zero wait. A DAG-Fluid node runs only in its own slot, so
            // a source first polled inside its job-0 slot would otherwise go
            // back to sleep and could miss the whole slot waiting for that
            // wake-up (2.7-4.3 ms on the real machine, 2026-11-30).
            if now >= tick_time {
                self.advance(tick_time, now);
                return Poll::Ready(Some(tick_time));
            }
            let wait_duration = tick_time.saturating_duration_since(now);
            let sleep_future = Box::pin(Sleep::new(wait_duration));
            self.delay = Some(sleep_future);
        }

        let sleep_future = self.delay.as_mut().unwrap();
        match sleep_future.as_mut().poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(_) => {
                let now = Instant::now();
                self.advance(tick_time, now);
                self.delay = None;

                Poll::Ready(Some(tick_time))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::pin::pin;
    use futures::task::noop_waker_ref;

    /// A tick that is already due is returned by the first poll itself,
    /// without a `Sleep` (whose first poll is always `Pending`).
    #[test]
    fn due_tick_is_ready_on_first_poll() {
        let start = Instant::now();
        let period = Duration::from_millis(10);
        let mut interval = pin!(interval_at(start, period, 0));
        let mut cx = Context::from_waker(noop_waker_ref());
        match interval.as_mut().poll_next(&mut cx) {
            Poll::Ready(Some(t)) => assert_eq!(t, start),
            other => panic!("expected the due tick, got {:?}", other.is_ready()),
        }
        assert!(interval.delay.is_none());
        assert_eq!(interval.next_tick_target(), start + period);
    }

    /// Burst: a tick missed by more than one period is caught up one period
    /// at a time, each returned at once.
    #[test]
    fn missed_ticks_burst_without_sleeping() {
        let now = Instant::now();
        let period = Duration::from_millis(1);
        let Some(start) = now.checked_sub(Duration::from_millis(5)) else {
            return; // the test process started less than 5 ms ago
        };
        let mut interval = pin!(interval_at(start, period, 0));
        let mut cx = Context::from_waker(noop_waker_ref());
        for k in 0..3u32 {
            match interval.as_mut().poll_next(&mut cx) {
                Poll::Ready(Some(t)) => assert_eq!(t, start + period * k),
                _ => panic!("tick {k} should be ready"),
            }
        }
    }
}
