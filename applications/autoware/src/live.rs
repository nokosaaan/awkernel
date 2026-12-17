//! Live inputs from AWSIM over UDP (feature `live`): the closed-loop setup. The host
//! (`awkernel_script/awsim_bridge/awsim_bridge.py --feed`) forwards AWSIM's IMU and vehicle
//! velocity, the Main ECU NDT pose (Autoware's localization on the host), the MRM trigger and the
//! gate events to `LIVE_PORT`, one row per line in the `replay` CSV layouts, prefixed by its kind:
//!
//! | kind | columns after the kind |
//! |---|---|
//! | `imu` | `imu_raw.csv` |
//! | `vel` | `velocity_status.csv` |
//! | `pose` | `pose_with_covariance.csv` |
//! | `trig` | `mrm_trigger.csv` |
//! | `gate` | `gate_events.csv` |
//! | `traj` | one trajectory point: `stamp_sec,stamp_nsec,index,count,x,y,z,qx,qy,qz,qw,v` |
//!
//! Stamps: the host's ROS clock (AWSIM's sim time) is not shared with the Awkernel uptime, so
//! the IMU / velocity / pose stamps are mapped onto the uptime by an estimated offset
//! (`uptime = ros + offset`, see [`ClockMap`]) instead of being replaced by the arrival time.
//! The relative timing of the measurements is then the sensors' own, as on a time-synchronised
//! ECU pair, and the EKF compensates the pose delay (NDT processing + transport) as upstream
//! does with the pose header stamp. Input ages measured downstream run from the measurement,
//! not from the arrival. Trigger and gate rows are events that act on arrival and keep the
//! arrival time. Before the first IMU row (no offset yet) every input keeps its arrival time.
//!
//! `traj` is the Main ECU planning output (`/planning/trajectory`, the fixed route republished
//! by run_a_scenario.py), split into one row per point because a whole trajectory does not fit
//! the receive buffer. A trajectory is complete when all `count` points of one stamp arrived in
//! order; a partial one (lost datagram) is dropped. The route embedded at build time
//! (`TRAJECTORY_CSV_PATH`) is followed until the first complete one arrives.

use alloc::{sync::Arc, vec::Vec};
use awkernel_lib::sync::mutex::{MCSNode, Mutex};
use core::sync::atomic::{AtomicU32, Ordering};

use ekf_localizer::{PoseWithCovariance, PoseWithCovarianceStamped};
use imu_driver::ImuCsvRow;
use localization_types::{ConstantJerkDecelerationTrigger, Instant, TrajectoryPoint};
use vehicle_velocity_converter::VelocityCsvRow;

use crate::awsim_rows::{gate_row, load_trajectory, pose_row, trajectory_point_row, trigger_row};
use crate::nodes::GateInput;
use crate::shared::Latest;
use crate::{
    get_awkernel_uptime_timestamp, imu_row, velocity_row, INTERFACE_ID, TRAJECTORY_CSV_DATA_STR,
};

/// Guest port the host feeds (QEMU: `hostfwd=udp::26200-10.0.2.64:26200`).
pub const LIVE_PORT: u16 = 26200;

static IMU: Latest<(ImuCsvRow, u64)> = Latest::new();
static VELOCITY: Latest<(VelocityCsvRow, u64)> = Latest::new();
/// The newest pose not yet taken by the pose estimator node.
static POSE: Mutex<Option<PoseWithCovarianceStamped>> = Mutex::new(None);
static TRIGGER: Latest<ConstantJerkDecelerationTrigger> = Latest::new();
static GATE: Latest<GateInput> = Latest::new();
/// The newest complete trajectory not yet taken by the follower.
static TRAJECTORY: Mutex<Option<Arc<Vec<TrajectoryPoint>>>> = Mutex::new(None);
/// The trajectory being assembled: (stamp, count, points so far).
static TRAJECTORY_PARTIAL: Mutex<Option<(u64, usize, Vec<TrajectoryPoint>)>> = Mutex::new(None);
static TRAJECTORIES_COMPLETE: AtomicU32 = AtomicU32::new(0);
static TRAJECTORIES_DROPPED: AtomicU32 = AtomicU32::new(0);

/// ROS (host sim) clock -> Awkernel uptime.
///
/// `offset = arrival - ros stamp` of the IMU / velocity rows, which AWSIM publishes right after
/// its physics step, so their smallest offset is the pure clock difference plus the shortest
/// transport. The minimum is taken over the current and the previous `CLOCK_BUCKET_NS` bucket
/// (1-2 s), so a sample that happened to queue does not shift it, and a sim clock that drifts
/// (AWSIM ran at ~0.9997 of real time) or jumps after a stall is followed within 2 s. O(1),
/// no allocation: only the receiver task writes it.
struct ClockMap {
    bucket_start: u64,
    current_min: Option<i64>,
    previous_min: Option<i64>,
}

const CLOCK_BUCKET_NS: u64 = 1_000_000_000;

impl ClockMap {
    const fn new() -> Self {
        Self {
            bucket_start: 0,
            current_min: None,
            previous_min: None,
        }
    }

    fn add(&mut self, ros_ns: u64, arrival: u64) {
        let (Ok(ros), Ok(arr)) = (i64::try_from(ros_ns), i64::try_from(arrival)) else {
            return;
        };
        let offset = arr.saturating_sub(ros);
        if arrival.saturating_sub(self.bucket_start) >= CLOCK_BUCKET_NS {
            self.previous_min = self.current_min;
            self.current_min = None;
            self.bucket_start = arrival;
        }
        self.current_min = Some(self.current_min.map_or(offset, |m| m.min(offset)));
    }

    fn offset(&self) -> Option<i64> {
        match (self.current_min, self.previous_min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}

static CLOCK: Mutex<ClockMap> = Mutex::new(ClockMap::new());
/// Mapped stamps later than their arrival (clamped): the offset was stale, e.g. after a jump.
static CLAMPED_STAMPS: AtomicU32 = AtomicU32::new(0);

fn clock_offset() -> Option<i64> {
    let mut node = MCSNode::new();
    let offset = CLOCK.lock(&mut node).offset();
    offset
}

/// A measurement stamp (ROS clock) on the uptime; `arrival` until the offset is known. Never
/// later than the arrival (a measurement cannot be newer than its delivery).
fn to_uptime(ros_ns: u64, arrival: u64) -> u64 {
    let Some(offset) = clock_offset() else {
        return arrival;
    };
    let mapped = i64::try_from(ros_ns)
        .ok()
        .map(|ros| ros.saturating_add(offset))
        .and_then(|t| u64::try_from(t).ok());
    match mapped {
        Some(t) if t <= arrival => t,
        _ => {
            CLAMPED_STAMPS.fetch_add(1, Ordering::Relaxed);
            arrival
        }
    }
}

/// An Awkernel uptime stamp on the host ROS clock (for the outputs the bridge restamps);
/// `None` until the offset is known.
pub fn to_ros_ns(uptime: u64) -> Option<u64> {
    let offset = clock_offset()?;
    i64::try_from(uptime)
        .ok()
        .map(|t| t.saturating_sub(offset))
        .and_then(|t| u64::try_from(t).ok())
}

static RECEIVED: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
static MALFORMED: AtomicU32 = AtomicU32::new(0);
const KINDS: [&str; 6] = ["imu", "vel", "pose", "trig", "gate", "traj"];

/// Set the followed route (the only embedded input).
pub fn load() -> Result<(), &'static str> {
    let points = load_trajectory(TRAJECTORY_CSV_DATA_STR)?;
    log::info!(
        "live: {} trajectory points; inputs on UDP port {}",
        points,
        LIVE_PORT
    );
    Ok(())
}

/// Nothing to align: inputs carry their arrival time.
pub fn start() {}

pub fn imu() -> Option<(ImuCsvRow, u64)> {
    IMU.get()
}

pub fn velocity() -> Option<(VelocityCsvRow, u64)> {
    VELOCITY.get()
}

/// The newest pose received since the previous call.
pub fn next_pose() -> Option<PoseWithCovarianceStamped> {
    let mut node = MCSNode::new();
    let pose = POSE.lock(&mut node).take();
    pose
}

/// The newest complete trajectory received since the previous call.
pub fn next_trajectory() -> Option<Arc<Vec<TrajectoryPoint>>> {
    let mut node = MCSNode::new();
    let trajectory = TRAJECTORY.lock(&mut node).take();
    trajectory
}

/// (complete, dropped partial) trajectories so far.
pub fn trajectory_counts() -> (u32, u32) {
    (
        TRAJECTORIES_COMPLETE.load(Ordering::Relaxed),
        TRAJECTORIES_DROPPED.load(Ordering::Relaxed),
    )
}

/// Add one point; publish the trajectory when its last point arrives.
fn add_trajectory_point(stamp: u64, index: usize, count: usize, point: TrajectoryPoint) {
    if count == 0 || count > trajectory_follower::MAX_TRAJECTORY_POINTS {
        TRAJECTORIES_DROPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let complete = {
        let mut node = MCSNode::new();
        let mut partial = TRAJECTORY_PARTIAL.lock(&mut node);
        if index == 0 {
            if partial.is_some() {
                TRAJECTORIES_DROPPED.fetch_add(1, Ordering::Relaxed);
            }
            let mut points = Vec::with_capacity(count);
            points.push(point);
            *partial = Some((stamp, count, points));
        } else {
            let in_order = matches!(
                partial.as_ref(),
                Some((s, c, points)) if *s == stamp && *c == count && points.len() == index
            );
            match (in_order, partial.as_mut()) {
                (true, Some((_, _, points))) => points.push(point),
                _ => {
                    // Count the broken trajectory once; its remaining points are ignored.
                    if partial.take().is_some() {
                        TRAJECTORIES_DROPPED.fetch_add(1, Ordering::Relaxed);
                    }
                    return;
                }
            }
        }
        match partial.as_ref() {
            Some((_, c, points)) if points.len() == *c => partial.take().map(|(_, _, points)| points),
            _ => None,
        }
    };
    if let Some(points) = complete {
        TRAJECTORIES_COMPLETE.fetch_add(1, Ordering::Relaxed);
        let mut node = MCSNode::new();
        *TRAJECTORY.lock(&mut node) = Some(Arc::new(points));
    }
}

/// The newest trigger message (off until the first one arrives).
pub fn trigger_state() -> ConstantJerkDecelerationTrigger {
    TRIGGER.get().unwrap_or(ConstantJerkDecelerationTrigger {
        stamp: Instant::now(),
        ..Default::default()
    })
}

/// The newest gate state from the host (builtin source, not paused, until the first one).
pub fn gate_state() -> GateInput {
    GATE.get().unwrap_or_default()
}

/// Live inputs never run out.
pub fn finished() -> bool {
    false
}

pub async fn start_receiver() {
    awkernel_async_lib::spawn(
        "live_input_receiver".into(),
        receiver_task(),
        awkernel_async_lib::scheduler::SchedulerType::GEDF(5),
    )
    .await;
}

async fn receiver_task() {
    let config = awkernel_async_lib::net::udp::UdpConfig {
        port: Some(LIVE_PORT),
        ..Default::default()
    };
    let mut socket =
        match awkernel_async_lib::net::udp::UdpSocket::bind_on_interface(INTERFACE_ID, &config) {
            Ok(socket) => socket,
            Err(e) => {
                log::error!("live: failed to bind UDP port {}: {:?}", LIVE_PORT, e);
                return;
            }
        };
    log::info!("live: receiving inputs on UDP port {}", LIVE_PORT);

    let mut buf = alloc::vec![0u8; 8192];
    let mut packets: u64 = 0;
    loop {
        let n = match socket.recv(&mut buf).await {
            Ok((n, _, _)) => n,
            Err(e) => {
                log::warn!("live: receive failed: {:?}", e);
                continue;
            }
        };
        let arrival = get_awkernel_uptime_timestamp();
        match core::str::from_utf8(&buf[..n]) {
            Ok(text) => {
                for line in text.lines().filter(|l| !l.is_empty()) {
                    if let Err(e) = handle_line(line, arrival) {
                        MALFORMED.fetch_add(1, Ordering::Relaxed);
                        log::warn!("live: dropped row ({e}): {line}");
                    }
                }
            }
            Err(_) => {
                MALFORMED.fetch_add(1, Ordering::Relaxed);
            }
        }
        packets += 1;
        if packets == 1 || packets % 1000 == 0 {
            log_counts(packets);
        }
    }
}

fn log_counts(packets: u64) {
    let counts: Vec<u32> = RECEIVED.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let (complete, dropped) = trajectory_counts();
    let offset_ms = clock_offset().map_or(f64::NAN, |o| o as f64 / 1e6);
    log::info!(
        "live: {} packets; {}={} {}={} {}={} {}={} {}={} {}={} (trajectories complete={} dropped={}) malformed={} clock_offset_ms={:.3} clamped_stamps={}",
        packets,
        KINDS[0],
        counts[0],
        KINDS[1],
        counts[1],
        KINDS[2],
        counts[2],
        KINDS[3],
        counts[3],
        KINDS[4],
        counts[4],
        KINDS[5],
        counts[5],
        complete,
        dropped,
        MALFORMED.load(Ordering::Relaxed),
        offset_ms,
        CLAMPED_STAMPS.load(Ordering::Relaxed)
    );
}

/// One `kind,col,col,...` row; the recorded stamp is replaced by `arrival`.
fn handle_line(line: &str, arrival: u64) -> Result<(), &'static str> {
    let mut fields: Vec<&str> = line.split(',').collect();
    if fields.is_empty() {
        return Err("empty row");
    }
    let kind = fields.remove(0);
    let index = KINDS
        .iter()
        .position(|k| *k == kind)
        .ok_or("unknown input kind")?;
    match index {
        0 => {
            let row = imu_row(&fields)?;
            {
                let mut node = MCSNode::new();
                CLOCK.lock(&mut node).add(row.timestamp, arrival);
            }
            let stamp = to_uptime(row.timestamp, arrival);
            IMU.set((row, stamp));
        }
        1 => {
            let row = velocity_row(&fields)?;
            {
                let mut node = MCSNode::new();
                CLOCK.lock(&mut node).add(row.timestamp, arrival);
            }
            let stamp = to_uptime(row.timestamp, arrival);
            VELOCITY.set((row, stamp));
        }
        2 => {
            let (ros_ns, pose, covariance) = pose_row(&fields)?;
            let msg = PoseWithCovarianceStamped {
                header: common_types::Header {
                    frame_id: "map",
                    timestamp: to_uptime(ros_ns, arrival),
                },
                pose: PoseWithCovariance { pose, covariance },
            };
            let mut node = MCSNode::new();
            *POSE.lock(&mut node) = Some(msg);
        }
        3 => {
            let (_, trigger, target_acceleration, target_jerk) = trigger_row(&fields)?;
            TRIGGER.set(ConstantJerkDecelerationTrigger {
                stamp: crate::bridge::ns_to_instant(arrival),
                trigger,
                target_acceleration,
                target_jerk,
            });
        }
        4 => GATE.set(gate_row(&fields)?.1),
        _ => {
            let (stamp, index, count, point) = trajectory_point_row(&fields)?;
            add_trajectory_point(stamp, index, count, point);
        }
    }
    RECEIVED[index].fetch_add(1, Ordering::Relaxed);
    Ok(())
}
