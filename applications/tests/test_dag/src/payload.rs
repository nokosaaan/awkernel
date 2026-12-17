//! Publish/subscribe latency by message size (journal evaluation).
//!
//! The same DAG shape as the default `test_dag` (source -> node1 -> node2 /
//! node3 -> sink), with a `PAYLOAD_BYTES`-byte payload on every edge:
//!
//! - `payload`: the payload is a `[u8; PAYLOAD_BYTES]` passed by value, so
//!   the bytes are copied whenever the message is cloned or moved (the
//!   publisher clones it for every subscriber).
//! - `payload_arc`: the payload is an `Arc<[u8; PAYLOAD_BYTES]>`, so only the
//!   pointer is copied (zero-copy in the single address space).
//!
//! Both are the message types of the RTNS/ECRTS evaluation on the Raspberry
//! Pi 4. The period number is not part of the message: the kernel carries it
//! (`period-index-propagation`), so a message is exactly `PAYLOAD_BYTES`.
//!
//! The latency itself is recorded by the kernel (`PERF_PUBSUB` in the perf
//! report: publish time right before the send, subscribe time right after
//! every input of the receiving node arrived), so the nodes do nothing but
//! forward the payload. Nothing is logged per period, to keep the serial
//! port quiet during the trace window.

use alloc::{borrow::Cow, vec};
use awkernel_async_lib::{
    dag::{create_dag, finish_create_dags},
    scheduler::SchedulerType,
};
use awkernel_lib::{cpu::CpuSet, delay::wait_microsec};
use core::time::Duration;

/// Payload size in bytes, from the build-time env var
/// `TEST_DAG_PAYLOAD_BYTES` (default 1024).
pub const PAYLOAD_BYTES: usize = parse_usize_or(option_env!("TEST_DAG_PAYLOAD_BYTES"), 1024);

/// Period of the source. The same 100 ms as the RTNS/ECRTS evaluation.
const PERIOD: Duration = Duration::from_millis(100);

/// The sink's relative deadline: the period (implicit deadline).
const RELATIVE_DEADLINE: Duration = PERIOD;

#[cfg(feature = "payload_arc")]
type Payload = alloc::sync::Arc<[u8; PAYLOAD_BYTES]>;
#[cfg(not(feature = "payload_arc"))]
type Payload = [u8; PAYLOAD_BYTES];

fn make_payload() -> Payload {
    let data = [0xA5u8; PAYLOAD_BYTES];
    #[cfg(feature = "payload_arc")]
    let data = alloc::sync::Arc::new(data);
    data
}

/// node1 forwards its input on both outputs: a copy of the bytes for
/// `[u8; N]`, a second reference for `Arc`.
#[cfg(feature = "payload_arc")]
fn fork(p: Payload) -> (Payload, Payload) {
    (p.clone(), p)
}
#[cfg(not(feature = "payload_arc"))]
fn fork(p: Payload) -> (Payload, Payload) {
    (p, p)
}

const fn parse_usize_or(value: Option<&str>, default: usize) -> usize {
    let Some(value) = value else {
        return default;
    };
    let bytes = value.as_bytes();
    assert!(!bytes.is_empty(), "TEST_DAG_PAYLOAD_BYTES is empty");
    let mut result: usize = 0;
    let mut i = 0;
    while i < bytes.len() {
        let digit = bytes[i];
        assert!(
            digit.is_ascii_digit(),
            "TEST_DAG_PAYLOAD_BYTES is not decimal"
        );
        result = match result.checked_mul(10) {
            Some(v) => match v.checked_add((digit - b'0') as usize) {
                Some(v) => v,
                None => panic!("TEST_DAG_PAYLOAD_BYTES overflows usize"),
            },
            None => panic!("TEST_DAG_PAYLOAD_BYTES overflows usize"),
        };
        i += 1;
    }
    result
}

fn edf() -> SchedulerType {
    SchedulerType::EDF(RELATIVE_DEADLINE.as_micros() as u64, CpuSet::all())
}

pub async fn run() {
    wait_microsec(1_000_000);

    log::info!(
        "test_dag payload: {PAYLOAD_BYTES} bytes, {}, period {} ms",
        if cfg!(feature = "payload_arc") {
            "Arc<[u8; N]> (shared)"
        } else {
            "[u8; N] (copied)"
        },
        PERIOD.as_millis()
    );

    let dag = create_dag();

    dag.register_periodic_reactor::<_, (Payload,)>(
        "payload_source".into(),
        || -> (Payload,) { (make_payload(),) },
        vec![Cow::from("payload0")],
        edf(),
        PERIOD,
        None,
    )
    .await;

    dag.register_reactor::<_, (Payload,), (Payload, Payload)>(
        "payload_node1".into(),
        |(p,): (Payload,)| -> (Payload, Payload) { fork(p) },
        vec![Cow::from("payload0")],
        vec![Cow::from("payload1"), Cow::from("payload2")],
        edf(),
        None,
    )
    .await;

    dag.register_reactor::<_, (Payload,), (Payload,)>(
        "payload_node2".into(),
        |(p,): (Payload,)| -> (Payload,) { (p,) },
        vec![Cow::from("payload1")],
        vec![Cow::from("payload3")],
        edf(),
        None,
    )
    .await;

    dag.register_reactor::<_, (Payload,), (Payload,)>(
        "payload_node3".into(),
        |(p,): (Payload,)| -> (Payload,) { (p,) },
        vec![Cow::from("payload2")],
        vec![Cow::from("payload4")],
        edf(),
        None,
    )
    .await;

    dag.register_sink_reactor::<_, (Payload, Payload)>(
        "payload_sink".into(),
        |(a, b): (Payload, Payload)| {
            // Touch both inputs so neither is optimized away.
            core::hint::black_box((a.len(), b.len()));
        },
        vec![Cow::from("payload3"), Cow::from("payload4")],
        edf(),
        RELATIVE_DEADLINE,
        None,
    )
    .await;

    match finish_create_dags(core::slice::from_ref(&dag)).await {
        Ok(_) => log::info!("DAG created successfully"),
        Err(errors) => {
            log::error!("DAG creation failed:");
            for error in errors {
                log::error!("- {error}");
            }
        }
    }
}
