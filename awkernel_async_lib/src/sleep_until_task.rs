//! Sleep a task until a specific time.

use super::{scheduler, time::Instant, Cancel};
use alloc::sync::Arc;
use awkernel_lib::sync::mutex::{MCSNode, Mutex};
use core::task::Poll;
use futures::{future::FusedFuture, Future};

#[cfg(not(feature = "std"))]
use alloc::boxed::Box;

#[must_use = "use `.await` to sleep"]
pub struct SleepUntil {
    state: Arc<Mutex<State>>,
    next: Instant,
}

#[derive(Debug)]
pub enum State {
    Ready,
    Wait,
    Canceled,
    Finished,
}

impl Future for SleepUntil {
    type Output = State;

    fn poll(
        self: core::pin::Pin<&mut Self>,
        cx: &mut core::task::Context<'_>,
    ) -> core::task::Poll<Self::Output> {
        let mut node = MCSNode::new();
        let mut guard = self.state.lock(&mut node);

        match &*guard {
            State::Wait => Poll::Pending,
            State::Canceled => Poll::Ready(State::Canceled),
            State::Finished => Poll::Ready(State::Finished),
            State::Ready => {
                // The caller may have been preempted since it chose `next`.
                // From here on it cannot be: `guard` keeps interrupts off.
                if self.next <= Instant::now() {
                    *guard = State::Finished;
                    return Poll::Ready(State::Finished);
                }

                let state = self.state.clone();
                let waker = cx.waker().clone();

                *guard = State::Wait;

                // Invoke `sleep_until_handler` after `self.next` time.
                scheduler::sleep_until_task(
                    Box::new(move || {
                        let mut node = MCSNode::new();
                        let mut guard = state.lock(&mut node);
                        if let State::Wait = &*guard {
                            *guard = State::Finished;
                            waker.wake();
                        }
                    }),
                    self.next,
                );

                Poll::Pending
            }
        }
    }
}

impl Cancel for SleepUntil {
    // Cancel sleep.
    fn cancel_unpin(&mut self) {
        let mut node = MCSNode::new();
        let mut guard = self.state.lock(&mut node);

        match &*guard {
            State::Ready | State::Wait => {
                *guard = State::Canceled;
            }
            _ => (),
        }
    }
}

impl SleepUntil {
    // Create a `Sleep`.
    pub(super) fn new(next: Instant) -> Self {
        let state = Arc::new(Mutex::new(State::Ready));
        Self { state, next }
    }
}

impl FusedFuture for SleepUntil {
    // Return true if the state is `Finished` or `Canceled`.
    fn is_terminated(&self) -> bool {
        let mut node = MCSNode::new();
        let guard = self.state.lock(&mut node);
        matches!(*guard, State::Finished | State::Canceled)
    }
}

impl Drop for SleepUntil {
    fn drop(&mut self) {
        let mut node = MCSNode::new();
        let mut guard = self.state.lock(&mut node);
        if let State::Wait = &*guard {
            *guard = State::Canceled;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::{pin::pin, task::Context, time::Duration};
    use futures::task::noop_waker_ref;

    #[test]
    fn a_time_already_passed_is_not_slept_for() {
        let mut cx = Context::from_waker(noop_waker_ref());
        let mut sleep = pin!(SleepUntil::new(Instant::now()));
        assert!(matches!(
            sleep.as_mut().poll(&mut cx),
            Poll::Ready(State::Finished)
        ));
        assert!(sleep.is_terminated());
    }

    #[test]
    fn a_future_time_is_slept_for() {
        let mut cx = Context::from_waker(noop_waker_ref());
        let mut sleep = pin!(SleepUntil::new(Instant::now() + Duration::from_secs(3600)));
        assert!(sleep.as_mut().poll(&mut cx).is_pending());
        assert!(!sleep.is_terminated());
    }
}
