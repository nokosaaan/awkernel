//! Replay of recorded inputs (feature `replay`): the open-loop setup where a rosbag of the
//! Autoware run (A) is converted to CSV and embedded at build time
//! (`awkernel_script/awsim_bridge/bag_to_awkernel_csv.py` writes these files).
//!
//! | env var at build time | CSV columns (header row first) |
//! |---|---|
//! | `IMU_CSV_PATH` | existing `imu_raw.csv` layout |
//! | `VELOCITY_CSV_PATH` | existing `velocity_status.csv` layout |
//! | `POSE_CSV_PATH` | `timestamp_sec,timestamp_nanosec,x,y,z,qx,qy,qz,qw,cov_0..cov_35` (Main ECU NDT output) |
//! | `TRAJECTORY_CSV_PATH` | `x,y,z,qx,qy,qz,qw,longitudinal_velocity_mps` (the fixed route) |
//! | `MRM_TRIGGER_CSV_PATH` | `timestamp_sec,timestamp_nanosec,trigger,target_acceleration,target_jerk` |
//! | `GATE_CSV_PATH` (optional) | `timestamp_sec,timestamp_nanosec,engaged,paused` |
//!
//! Timeline: bag time `t0` (the earliest IMU / velocity / pose stamp) is mapped to the DAG start
//! on the Awkernel clock. A row becomes due once `stamp - t0` has elapsed, and its header stamp is
//! that mapped time, so message ages and duplicate detection behave as on the original topics.
//!
//! The same API is provided by `live` (closed loop); `nodes` only calls it through `crate::input`.

use alloc::vec::Vec;
use awkernel_lib::sync::mutex::{MCSNode, Mutex};
use core::sync::atomic::{AtomicU64, Ordering};

use ekf_localizer::{Pose, PoseWithCovariance, PoseWithCovarianceStamped};
use imu_driver::ImuCsvRow;
use localization_types::{ConstantJerkDecelerationTrigger, Instant};
use vehicle_velocity_converter::VelocityCsvRow;

use crate::awsim_rows::{gate_row, load_trajectory, pose_row, trigger_row};
use crate::nodes::GateInput;
use crate::{
    bridge, get_awkernel_uptime_timestamp, parse_csv_records, GATE_CSV_DATA_STR, IMU_CSV_DATA,
    MRM_TRIGGER_CSV_DATA_STR, POSE_CSV_DATA_STR, TRAJECTORY_CSV_DATA_STR, VELOCITY_CSV_DATA,
};

#[derive(Clone)]
struct PoseRow {
    stamp_ns: u64,
    pose: Pose,
    covariance: [f64; 36],
}

#[derive(Clone, Copy)]
struct TriggerRow {
    stamp_ns: u64,
    trigger: bool,
    target_acceleration: f32,
    target_jerk: f32,
}

#[derive(Clone, Copy)]
struct GateRow {
    stamp_ns: u64,
    state: GateInput,
}

static POSES: Mutex<Vec<PoseRow>> = Mutex::new(Vec::new());
static TRIGGERS: Mutex<Vec<TriggerRow>> = Mutex::new(Vec::new());
static GATE_EVENTS: Mutex<Vec<GateRow>> = Mutex::new(Vec::new());

/// Bag time of the first sample, and the Awkernel uptime the replay started at.
static BAG_T0_NS: AtomicU64 = AtomicU64::new(0);
static START_UPTIME_NS: AtomicU64 = AtomicU64::new(0);

/// Read cursors: index of the next not-yet-due row of each stream.
static IMU_CURSOR: Mutex<usize> = Mutex::new(0);
static VELOCITY_CURSOR: Mutex<usize> = Mutex::new(0);
static POSE_CURSOR: Mutex<usize> = Mutex::new(0);
static TRIGGER_CURSOR: Mutex<usize> = Mutex::new(0);
static GATE_CURSOR: Mutex<usize> = Mutex::new(0);

/// Parse the replay CSVs, set the followed trajectory, and fix the bag time origin.
/// IMU / velocity rows are parsed by `initialize_csv_data` beforehand.
pub fn load() -> Result<(), &'static str> {
    let mut poses = Vec::new();
    parse_csv_records(POSE_CSV_DATA_STR, |f| {
        let (stamp_ns, pose, covariance) = pose_row(f)?;
        poses.push(PoseRow {
            stamp_ns,
            pose,
            covariance,
        });
        Ok(())
    })?;
    let mut triggers = Vec::new();
    parse_csv_records(MRM_TRIGGER_CSV_DATA_STR, |f| {
        let (stamp_ns, trigger, target_acceleration, target_jerk) = trigger_row(f)?;
        triggers.push(TriggerRow {
            stamp_ns,
            trigger,
            target_acceleration,
            target_jerk,
        });
        Ok(())
    })?;
    let mut gate = Vec::new();
    parse_csv_records(GATE_CSV_DATA_STR, |f| {
        let (stamp_ns, state) = gate_row(f)?;
        gate.push(GateRow { stamp_ns, state });
        Ok(())
    })?;
    let trajectory = load_trajectory(TRAJECTORY_CSV_DATA_STR)?;
    log::info!(
        "replay: {} poses, {} trigger rows, {} gate events, {} trajectory points",
        poses.len(),
        triggers.len(),
        gate.len(),
        trajectory
    );
    if gate.is_empty() {
        log::warn!("replay: no gate events recorded; the gate is engaged from the start");
    }

    let first_imu = unsafe { IMU_CSV_DATA.as_ref() }.and_then(|v| v.first().map(|r| r.timestamp));
    let first_vel =
        unsafe { VELOCITY_CSV_DATA.as_ref() }.and_then(|v| v.first().map(|r| r.timestamp));
    let first_pose = poses.first().map(|r| r.stamp_ns);
    let t0 = [first_imu, first_vel, first_pose]
        .into_iter()
        .flatten()
        .min()
        .ok_or("replay: no IMU, velocity or pose rows to replay")?;
    BAG_T0_NS.store(t0, Ordering::Relaxed);

    let mut node = MCSNode::new();
    *POSES.lock(&mut node) = poses;
    let mut node = MCSNode::new();
    *TRIGGERS.lock(&mut node) = triggers;
    let mut node = MCSNode::new();
    *GATE_EVENTS.lock(&mut node) = gate;
    Ok(())
}

/// Start the replay clock (called when the DAGs start).
pub fn start() {
    START_UPTIME_NS.store(get_awkernel_uptime_timestamp(), Ordering::Relaxed);
}

fn elapsed_ns() -> u64 {
    get_awkernel_uptime_timestamp().saturating_sub(START_UPTIME_NS.load(Ordering::Relaxed))
}

/// Bag stamp -> Awkernel uptime at which it is replayed.
pub fn to_uptime(stamp_ns: u64) -> u64 {
    START_UPTIME_NS
        .load(Ordering::Relaxed)
        .saturating_add(stamp_ns.saturating_sub(BAG_T0_NS.load(Ordering::Relaxed)))
}

/// Awkernel uptime -> bag (ROS) time, the inverse of [`to_uptime`] (for the outputs the bridge
/// restamps). `None` before the replay started.
pub fn to_ros_ns(uptime: u64) -> Option<u64> {
    let start = START_UPTIME_NS.load(Ordering::Relaxed);
    if start == 0 {
        return None;
    }
    BAG_T0_NS
        .load(Ordering::Relaxed)
        .checked_add(uptime.checked_sub(start)?)
}

/// Advance `cursor` past every due row; return the latest due row's index and whether it was
/// newly reached on this call. `None` before the first row is due.
fn latest_due<T>(
    rows: &[T],
    cursor: &Mutex<usize>,
    stamp_ns: impl Fn(&T) -> u64,
) -> Option<(usize, bool)> {
    let t0 = BAG_T0_NS.load(Ordering::Relaxed);
    let now = elapsed_ns();
    let mut node = MCSNode::new();
    let mut next = cursor.lock(&mut node);
    let before = *next;
    while let Some(row) = rows.get(*next) {
        if stamp_ns(row).saturating_sub(t0) > now {
            break;
        }
        *next += 1;
    }
    next.checked_sub(1).map(|idx| (idx, *next != before))
}

/// The newest due IMU row and its replay stamp (the first row before any is due).
pub fn imu() -> Option<(ImuCsvRow, u64)> {
    let csv = unsafe { IMU_CSV_DATA.as_ref() }?;
    let (idx, _) = latest_due(csv, &IMU_CURSOR, |r| r.timestamp).unwrap_or((0, false));
    csv.get(idx)
        .map(|row| (row.clone(), to_uptime(row.timestamp)))
}

/// The newest due velocity row and its replay stamp.
pub fn velocity() -> Option<(VelocityCsvRow, u64)> {
    let csv = unsafe { VELOCITY_CSV_DATA.as_ref() }?;
    let (idx, _) = latest_due(csv, &VELOCITY_CURSOR, |r| r.timestamp).unwrap_or((0, false));
    csv.get(idx)
        .map(|row| (row.clone(), to_uptime(row.timestamp)))
}

/// The newest pose that became due since the previous call (`/localization/pose_estimator/
/// pose_with_covariance` from the Main ECU), stamped on the Awkernel clock.
pub fn next_pose() -> Option<PoseWithCovarianceStamped> {
    let mut node = MCSNode::new();
    let poses = POSES.lock(&mut node);
    let (idx, is_new) = latest_due(&poses, &POSE_CURSOR, |r| r.stamp_ns)?;
    if !is_new {
        return None;
    }
    let row = poses.get(idx)?;
    Some(PoseWithCovarianceStamped {
        header: common_types::Header {
            frame_id: "map",
            timestamp: to_uptime(row.stamp_ns),
        },
        pose: PoseWithCovariance {
            pose: row.pose,
            covariance: row.covariance,
        },
    })
}

/// No trajectory stream in replay: the recorded route is set once at load and held, which is
/// what the follower does after a trajectory cut anyway.
pub fn next_trajectory() -> Option<alloc::sync::Arc<Vec<localization_types::TrajectoryPoint>>> {
    None
}

/// The recorded MRM trigger state at the current replay time (off before the first row).
pub fn trigger_state() -> ConstantJerkDecelerationTrigger {
    let mut node = MCSNode::new();
    let triggers = TRIGGERS.lock(&mut node);
    let row = latest_due(&triggers, &TRIGGER_CURSOR, |r| r.stamp_ns)
        .and_then(|(idx, _)| triggers.get(idx).copied());
    match row {
        Some(r) => ConstantJerkDecelerationTrigger {
            stamp: bridge::ns_to_instant(to_uptime(r.stamp_ns)),
            trigger: r.trigger,
            target_acceleration: r.target_acceleration,
            target_jerk: r.target_jerk,
        },
        None => ConstantJerkDecelerationTrigger {
            stamp: Instant::now(),
            ..Default::default()
        },
    }
}

/// The recorded gate state (source selection, ADAPI pause) at the current replay time. Before
/// the first event the gate holds its builtin source; without any events (bags recorded before
/// they were), it is engaged from the start as in the earlier replays.
pub fn gate_state() -> GateInput {
    let mut node = MCSNode::new();
    let events = GATE_EVENTS.lock(&mut node);
    if events.is_empty() {
        return GateInput {
            engaged: true,
            paused: false,
        };
    }
    latest_due(&events, &GATE_CURSOR, |r| r.stamp_ns)
        .and_then(|(idx, _)| events.get(idx).map(|r| r.state))
        .unwrap_or_default()
}

/// Whether every replay stream has run out (logged once by the caller).
pub fn finished() -> bool {
    let imu_len = unsafe { IMU_CSV_DATA.as_ref() }.map_or(0, Vec::len);
    let mut node = MCSNode::new();
    let imu_next = *IMU_CURSOR.lock(&mut node);
    imu_next >= imu_len
}
