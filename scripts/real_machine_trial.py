#!/usr/bin/env python3
"""Automates one or more real-machine trial cycles:

  wait for target reachable over SSH
  -> pick DAG(s) to stage and stage them (see "Two selection modes" below)
  -> build awkernel with them embedded (RD_GEN_DAGS_DIR) and perf_timeline
  -> start minicom logging to <log-dir>/trace_<n>_<algorithm>.log
  -> set the target's next boot to PXE (bcdedit or efibootmgr, see
     --target-os) and reboot it
  -> wait for the measurement output to finish (PERF_END in the log, or a timeout)
  -> stop minicom, record the trial in <log-dir>/dag_selection.json

Results stay out of the awkernel tree. --log-dir defaults to
<manifest dir>/real_machine/ with --trials-jsonl (next to the manifest,
params and ratio CSV theory_vs_reality writes), else to
<results root>/<YYYYmmdd-HHMMSS>_pool/, where the results root is
$AWKERNEL_TRIALS_DIR or ~/ws/awkernel_script/rd_gen_trials. The cached
PXE boot entry lives in ~/.cache/awkernel/ so every run reuses it.

Run repeatedly with --trials N to fire off N trials unattended.

Two selection modes (mutually exclusive):
  - Default (single-DAG): picks the next not-yet-used dag_<N>.yaml from
    --pool-dir (ascending N), one DAG per trial.
  - --trials-jsonl PATH (group-of-8): reads the JSON-Lines manifest
    rd_gen_to_dags's theory_vs_reality.rs writes one record per trial to
    (files from the removed acceptance_ratio.rs are still read), and
    consumes it round-robin across u_norm levels (one trial
    from each level, then the next trial from each level, ...) rather than
    the file's own order (every trial of one level before the next) -- see
    load_trials_jsonl's own doc comment -- so a batch that's cut short
    still covers every level. Whichever record is picked, the exact task
    set an offline trial predicted as (in)admissible is the one actually
    staged and booted for real, not a fresh independent draw.
"""

import argparse
import json
import os
import pty
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_AWKERNEL_DIR = Path("/home/nokosan/ws/awkernel")
DEFAULT_POOL_DIR = Path("/home/nokosan/ws/RD-Gen/test/awkernel_theory_vs_reality_pool_fanout16/DAGs")
DEFAULT_STAGING_DIR = Path("/home/nokosan/ws/RD-Gen/test/awkernel_staged")
# Root of per-run result directories (also theory_vs_reality.rs's default).
DEFAULT_TRIALS_ROOT = Path.home() / "ws" / "awkernel_script" / "rd_gen_trials"
# The PXE boot entry does not depend on the run, so it is cached outside it.
BOOT_CACHE_PATH = Path.home() / ".cache" / "awkernel" / "real_machine_boot_entry.json"

# rd_gen_to_dags's admission policy (see build_dag.rs) is picked at kernel
# build time via cargo feature, not at runtime. Federated is rd_gen_to_dags
# without a policy feature; it still needs `rd_gen_to_dags` itself, since
# userland's default features are empty (without it no application is
# built in at all). Threaded into the build via the Makefile's
# EXTRA_FEATURES (see run_build).
#
# DAG-Fluid (DP-Wrap dispatch, scheduler::dp_wrap / dag_sched::planner) in
# three variants:
#   "dagfluid"       time-driven, one slot per DAG (any ready node of the
#                    DAG runs in it)
#   "dagfluid_node"  time-driven, one slot per node (the segments' active
#                    nodes; tau_seq keeps one DAG-level slot)
#   "dagfluid_event" event-driven: a segment starts when the previous one
#                    completes, planned at run time
# The two time-driven variants dispatch from the offline switch table that
# rd_gen_to_dags's build.rs plans at build time for the staged DAG set and
# RD_GEN_FLUID_POOL_CPUS pool CPUs (see FLUID_TABLE_ALGORITHMS).
ALGO_FEATURES = {
    "federated": "rd_gen_to_dags",
    "vfed": "rd_gen_vfed",
    "laxity": "rd_gen_laxity",
    "dagfluid": "rd_gen_dagfluid",
    "dagfluid_node": "rd_gen_dagfluid_node",
    "dagfluid_delay": "rd_gen_dagfluid_node",
    "dagfluid_event": "rd_gen_dagfluid_event",
}

# Algorithms whose kernel carries a build-time switch table: the table is
# planned for a fixed number of DAG-pool CPUs, and the kernel refuses (runs
# no DAG) when that differs from the target's actual pool. The build gets
# it as RD_GEN_FLUID_POOL_CPUS (see resolve_fluid_pool_cpus).
FLUID_TABLE_ALGORITHMS = {"dagfluid", "dagfluid_node", "dagfluid_delay"}

# The offline verdict for each algorithm in a theory_vs_reality.rs record
# (tried in order; None: no admission test, i.e. Laxity: it boots every set.
# The manifest's gedf_accepted is only for the analysis). The DAG-Fluid
# variants share DAG-Fluid's one admission test, except dagfluid_delay, whose
# plan also has to fit the run-time delays.
OFFLINE_VERDICT_KEYS = {
    "federated": ("accepted", "federated_accepted"),
    "vfed": ("vfed_accepted",),
    "laxity": None,
    "dagfluid": ("dag_fluid_accepted",),
    "dagfluid_node": ("dag_fluid_accepted",),
    "dagfluid_delay": ("dag_fluid_delay_accepted",),
    "dagfluid_event": ("dag_fluid_accepted",),
}


def offline_verdict(record, algorithm):
    """`record`'s offline admission verdict for `algorithm` (True/False), or
    None if the record has none for it."""
    keys = OFFLINE_VERDICT_KEYS.get(algorithm)
    if not keys:
        return None
    for key in keys:
        if key in record:
            return bool(record[key])
    return None


def resolve_fluid_pool_cpus(args, algorithm, trial_record):
    """DAG-pool CPU count the build plans the switch table for: --fluid-pool-cpus,
    else the manifest record's own real_cores (the core count its offline
    verdict was computed for). None for algorithms without a table."""
    if algorithm not in FLUID_TABLE_ALGORITHMS:
        return None
    if args.fluid_pool_cpus is not None:
        return args.fluid_pool_cpus
    if trial_record is not None and "real_cores" in trial_record:
        return int(trial_record["real_cores"])
    raise RuntimeError(
        f"--algorithms {algorithm}: the DAG-pool CPU count for the switch table is unknown "
        "(this record has no real_cores); pass --fluid-pool-cpus"
    )

# bcdedit's own field labels ("identifier"/"description") are localized to the
# target's Windows display language, so we don't match on them -- only on the
# GUID shape and on hint words that tend to survive localization (device/
# protocol names such as "Network"/"IPv4" are usually not translated).
#
# Deliberately does NOT include "efi network": on hardware with a generic
# "EFI Network" catch-all entry *and* a separate protocol-specific "EFI PXE
# 0 for IPv4 (<mac>)" entry, that generic entry sits earlier in `bcdedit
# /enum firmware`'s output and would match first, caching its GUID instead
# of the specific one -- which, when set as bootsequence, drops the target
# into an interactive "which network boot option" firmware menu instead of
# booting straight to PXE (confirmed 2026-09-24: cached
# {7863c0b7-...}/"EFI Network" instead of {7863c0b8-...}/"EFI PXE 0 for
# IPv4"). "ipv4"/"pxe" alone already match the specific entry.
BOOT_ENTRY_DESC_HINTS = ("ipv4", "pxe", "network boot")
GUID_RE = re.compile(r"\{[0-9a-fA-F-]{8,}\}")


def decode_console_output(raw: bytes) -> str:
    """Windows console output over SSH is UTF-8 on English systems but
    CP932 (Shift-JIS) on Japanese ones; try both before giving up lossily."""
    for encoding in ("utf-8", "cp932"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path, default):
    if not path.exists():
        return default
    with path.open() as f:
        return json.load(f)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


class SshResult:
    def __init__(self, returncode, stdout, stderr):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def ssh_run(host, user, remote_cmd, timeout=15, check=True):
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={timeout}",
        f"{user}@{host}",
        remote_cmd,
    ]
    raw = subprocess.run(cmd, capture_output=True, timeout=timeout + 5, check=False)
    result = SshResult(raw.returncode, decode_console_output(raw.stdout), decode_console_output(raw.stderr))
    if check and raw.returncode != 0:
        raise subprocess.CalledProcessError(raw.returncode, cmd, result.stdout, result.stderr)
    return result


def wait_for_ssh(host, user, timeout_secs, poll_interval=5):
    deadline = time.monotonic() + timeout_secs
    warned_auth_failure = False
    while time.monotonic() < deadline:
        try:
            ssh_run(host, user, "echo ok", timeout=5)
            return
        except subprocess.CalledProcessError as e:
            # "Permission denied" (no key registered / password auth needed)
            # won't ever resolve itself by retrying, unlike "connection
            # refused"/timeout while the target is mid-reboot -- silently
            # retrying it for the full timeout looks indistinguishable from
            # a genuine hang. Warn once, loudly, but keep polling anyway (in
            # case someone fixes it -- e.g. `ssh-copy-id` -- in another
            # terminal while this waits).
            if not warned_auth_failure and "permission denied" in (e.stderr or "").lower():
                warned_auth_failure = True
                print(
                    f"[ssh] WARNING: {user}@{host} rejected authentication "
                    f"(not just 'still booting') -- {e.stderr.strip()!r}. "
                    "Will keep polling, but this needs fixing on its own "
                    "(e.g. `ssh-copy-id`), not more waiting.",
                    file=sys.stderr,
                )
            time.sleep(poll_interval)
        except subprocess.TimeoutExpired:
            time.sleep(poll_interval)
    raise RuntimeError(f"{user}@{host} did not become SSH-reachable within {timeout_secs}s")


def discover_boot_entry_windows(host, user):
    result = ssh_run(host, user, "bcdedit /enum firmware", timeout=15)
    # Entries are separated by a blank line; the GUID and the hint words we
    # look for can be anywhere within an entry's block regardless of which
    # (localized) field label they sit under.
    blocks = re.split(r"\r?\n\s*\r?\n", result.stdout.strip())
    for block in blocks:
        guid_match = GUID_RE.search(block)
        if not guid_match:
            continue
        if any(hint in block.lower() for hint in BOOT_ENTRY_DESC_HINTS):
            guid = guid_match.group(0).strip("{}")
            summary = " / ".join(line.strip() for line in block.splitlines() if line.strip())
            return guid, summary
    raise RuntimeError(
        "no network-boot firmware entry found in `bcdedit /enum firmware` output "
        "(looked for a block containing a GUID and one of: " + ", ".join(BOOT_ENTRY_DESC_HINTS) + ")\n"
        "raw output:\n" + result.stdout
    )


def discover_boot_entry_linux(host, user, target_mac):
    # `efibootmgr -v` writes the same MAC in at least two different
    # delimiter styles on the same line -- "EFI PXE 0 for IPv4
    # (80-FA-5B-79-11-E1)" (hyphens) alongside "MAC(80fa5b7911e1,0)" (no
    # delimiter at all) -- so comparing after stripping all ':'/'-' from
    # both sides is what actually matches reliably, not a straight
    # colon-normalized substring check.
    result = ssh_run(host, user, "sudo efibootmgr -v", timeout=15)
    mac_needle = re.sub(r"[:-]", "", target_mac.lower())
    matches = []
    for line in result.stdout.splitlines():
        if mac_needle in re.sub(r"[:-]", "", line.lower()):
            m = re.match(r"Boot([0-9A-Fa-f]{4})", line.strip())
            if m:
                matches.append((m.group(1), line.strip()))
    if not matches:
        raise RuntimeError(
            f"no `efibootmgr -v` entry found whose MAC matches {target_mac}\n"
            "raw output:\n" + result.stdout
        )
    # A NIC with both IPv4 and IPv6 firmware boot entries (and sometimes a
    # stale duplicate of one) shares the same MAC across all of them --
    # prefer an explicit IPv4 entry so we don't end up on IPv6 or a
    # coincidental first match.
    ipv4_matches = [m for m in matches if "ipv4" in m[1].lower()]
    return (ipv4_matches or matches)[0]


def get_boot_entry(host, user, cache_path, force_rediscover, target_os, target_mac):
    cache = load_json(cache_path, {})
    if not force_rediscover and cache.get("target_os") == target_os and "value" in cache:
        return cache["value"]
    if target_os == "windows":
        value, description = discover_boot_entry_windows(host, user)
    else:
        value, description = discover_boot_entry_linux(host, user, target_mac)
    save_json(cache_path, {
        "target_os": target_os, "value": value, "description": description, "discovered_at": now_iso(),
    })
    print(f"[boot-entry] discovered {value} ({description}), cached at {cache_path}")
    return value


def trigger_reboot_to_pxe(host, user, target_os, value):
    if target_os == "windows":
        ssh_run(host, user, f"bcdedit /set {{fwbootmgr}} bootsequence {{{value}}}", timeout=15)
        reboot_cmd = "shutdown /r /t 0"
    else:
        ssh_run(host, user, f"sudo efibootmgr --bootnext {value}", timeout=15)
        reboot_cmd = "sudo reboot"
    # The target reboots as soon as this runs, so the ssh session itself may
    # be torn down mid-flight -- that is expected, not a failure.
    try:
        ssh_run(host, user, reboot_cmd, timeout=10)
    except subprocess.SubprocessError:
        pass


def select_next_dag(pool_dir, used_files):
    candidates = sorted(
        (p for p in pool_dir.glob("dag_*.yaml") if p.name not in used_files),
        key=lambda p: int(p.stem.removeprefix("dag_")) if p.stem.removeprefix("dag_").isdigit() else 1 << 62,
    )
    if not candidates:
        raise RuntimeError(f"no unused dag_<N>.yaml left under {pool_dir}")
    return candidates[0]


def stage_dag(src, staging_dir):
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)
    dst = staging_dir / src.name
    shutil.copyfile(src, dst)
    return dst


def load_trials_jsonl(path, include_rejected=False, algorithms=("federated",)):
    """Every record from a --trials-jsonl file (one per resampled trial),
    reordered round-robin across u_norm levels -- one trial from the lowest
    level, then one from the next, ... then back to the lowest level's next
    trial, and so on -- instead of the file's own order (every trial of one
    level before moving to the next). A batch of real-machine trials that
    gets cut short this way still covers every u_norm level instead of only
    ever reaching the lowest ones.

    Accepts either schema this file's own JSONL producers write: this
    repo's newer `theory_vs_reality.rs` (`{"u_norm","trial","dags_dir",
    "dags","accepted"}` -- one shared Federated-only `accepted` flag, and a
    *per-record* `dags_dir` naming the pool it drew from (a single core-
    count-independent pool, windowed per u_norm by that file itself), unlike
    the removed `acceptance_ratio.rs`'s own
    `{"u_norm","trial","dags","federated_accepted","vfed_accepted",
    "dag_fluid_accepted"}`, which has no `dags_dir` at all -- for that
    schema, `--pool-dir` supplies the (single, shared) directory instead;
    see `run_trial`. By default only ACCEPTed records are kept -- a
    real-machine boot of a record this file's own offline prediction already
    calls infeasible mostly just burns a trial slot -- pass
    `include_rejected=True` (`--include-rejected`) to keep REJECTed ones too,
    e.g. to spot-check that they really do fail admission on real hardware.
    A record counts as ACCEPTed if any of `algorithms` (the --algorithms this
    run boots) accepts it offline (see `offline_verdict`; an algorithm with
    no offline test, e.g. Laxity, accepts every record).

    Each record's position in this reordering (0-based) is what
    `select_next_group`/the state file's "trials_jsonl_line" index by --
    it is processing order, not the record's actual line number in the
    file."""
    by_u_norm = {}
    with path.open() as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(f"{path}:{line_no}: not valid JSON: {e}") from e
            if "timing" in record:
                # paper_setting_comparison.rs's --trials-jsonl: its verdicts
                # are for per-trial C/L/T/D draws the YAML files don't carry,
                # so booting the files would test a different task set.
                raise RuntimeError(
                    f"{path}:{line_no}: a paper_setting_comparison record (per-trial "
                    "timing not in the YAML); use theory_vs_reality.rs's manifest"
                )
            if not include_rejected:
                verdicts = [offline_verdict(record, a) for a in algorithms]
                if not any(v is None or v for v in verdicts):
                    continue
            by_u_norm.setdefault(record["u_norm"], []).append(record)

    if not by_u_norm:
        raise RuntimeError(
            f"{path} has no {'trial' if include_rejected else 'ACCEPTed trial'} records"
        )

    # Dict insertion order == ascending u_norm here, since
    # theory_vs_reality.rs sweeps u_norm_min -> u_norm_max and appends each
    # level's trials in that order as it goes.
    levels = list(by_u_norm.values())
    ordered = []
    for col in range(max(len(level) for level in levels)):
        for level in levels:
            if col < len(level):
                ordered.append(level[col])
    return ordered


def select_next_group(trials, consumed_count):
    """The next not-yet-consumed record from `trials` (see
    `load_trials_jsonl` for its round-robin ordering) -- consumed_count is
    how many of its leading records earlier invocations already used
    (tracked via each state record's own "trials_jsonl_line", not just
    len(state), since state may also hold single-DAG-mode records)."""
    if consumed_count >= len(trials):
        raise RuntimeError(
            f"no more trial records left: {len(trials)} available, {consumed_count} already used"
        )
    return consumed_count, trials[consumed_count]


def stage_group(dags_dir, dag_names, staging_dir):
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)
    staged = []
    for name in dag_names:
        src = dags_dir / name
        if not src.exists():
            raise RuntimeError(
                f"'{name}' (from trials.jsonl) not found under {dags_dir} -- "
                "is this the same RD-Gen pool the JSONL was generated from?"
            )
        dst = staging_dir / name
        shutil.copyfile(src, dst)
        staged.append(dst)
    return staged


# How a node's execution time is realized (rd_gen_to_dags' time_unit.rs):
# busy_work does a calibrated amount of work, so the time follows the core's
# speed; cpu_time runs until the task has been on a CPU for the specified
# time (the `rd_gen_cpu_time` userland feature), so the work follows it.
# cpu_time is the default: a node then uses exactly its WCET, which is what
# the schedulability analysis assumes, so a deviation from the theory is the
# scheduler's own. busy_work also stretches a node past its WCET under
# interference (HT, interrupts), mixing that in.
EXEC_MODE_FEATURES = {"busy_work": None, "cpu_time": "rd_gen_cpu_time"}
DEFAULT_EXEC_MODE = "cpu_time"

# The x86 LAPIC timer runs in periodic mode by default (a safety net against
# a lost edge-triggered interrupt, see `awkernel_lib::timer`); the
# `fully_one_shot_timer` userland feature arms it in true one-shot mode.
ONE_SHOT_TIMER_FEATURE = "fully_one_shot_timer"

# DAG-Fluid pool CPUs idle by polling instead of `hlt` (the
# `rd_gen_dagfluid_idle_poll` userland feature, see
# `dag_sched::planner::enable_idle_poll`). Added only for the dagfluid*
# algorithms: the other policies have no DAG-Fluid pool.
IDLE_POLL_FEATURE = "rd_gen_dagfluid_idle_poll"

# Only CPUs 1 to this many run DAGs (`awkernel_async_lib::scheduler::pool`).
DAG_POOL_ENV = "AWKERNEL_DAG_POOL_CPUS"

# Measurement: every trial is built with the perf report and the timeline
# (`perf_timeline`, which implies `perf_report`). The primary CPU records
# for AWKERNEL_PERF_SECS from AWKERNEL_PERF_DELAY_SECS after boot, then
# prints PERF_BEGIN .. (TRACE_BEGIN .. TRACE_END) .. PERF_END and reboots
# (see kernel/src/config.rs). Without it the kernel measures nothing.
MEASURE_FEATURE = "perf_timeline"
DEFAULT_PERF_DELAY_SECS = 2
DEFAULT_PERF_SECS = 10

# Run-time costs the DAG-Fluid switch table leaves room for, in microseconds
# (see fluid_offline::Overhead): argument name -> build.rs variable.
FLUID_OVERHEAD_ENV = {
    "fluid_edge_us": "RD_GEN_FLUID_EDGE_US",
    "fluid_node_us": "RD_GEN_FLUID_NODE_US",
    "fluid_slot_us": "RD_GEN_FLUID_SLOT_US",
}
# Where the threads go inside each deadline partition (build.rs):
# wrap = DP-Wrap in a fixed order, keep_cpu = stay on the same CPU.
FLUID_LAYOUT_ENV = "RD_GEN_FLUID_LAYOUT"
FLUID_LAYOUTS = ("wrap", "keep_cpu")
# none = all DAGs share the pool, per_dag = each DAG gets CPUs of its own,
# grouped = as per_dag, but DAGs share a cluster where per_dag does not fit.
FLUID_CLUSTERS_ENV = "RD_GEN_FLUID_CLUSTERS"
FLUID_CLUSTERS = ("none", "per_dag", "grouped")
# How early each DAG is planned to finish, at most (microseconds or "max").
FLUID_SLACK_ENV = "RD_GEN_FLUID_SLACK_US"

FLUID_OPTIONS = (*FLUID_OVERHEAD_ENV, "fluid_layout", "fluid_clusters", "fluid_slack_us")
# What build.rs does without any option.
FLUID_UNSET = {"fluid_edge_us": 0.0, "fluid_node_us": 0.0, "fluid_slot_us": 0.0,
               "fluid_layout": "wrap", "fluid_clusters": "none", "fluid_slack_us": "0"}
# DAG-Fluid as published admits (no delays, one pool), with everything that
# lowers misses without changing that: threads stay on their CPU inside each
# deadline partition, and spare capacity ends each DAG up to 10 ms early. Up to
# 10 ms, late nodes still find a free slot at once up to u_norm 0.6 (calculated
# for S1, 2026-12-24); planning as early as possible makes them wait.
FLUID_PLAIN = {**FLUID_UNSET, "fluid_layout": "keep_cpu", "fluid_slack_us": "10000"}
# dagfluid_delay: the delays come from the manifest or the command line.
FLUID_DELAY = {**FLUID_UNSET, "fluid_layout": "keep_cpu", "fluid_clusters": "per_dag", "fluid_slack_us": "2000"}
# Options that decide which task sets dagfluid_delay accepts.
FLUID_VERDICT_OPTIONS = (*FLUID_OVERHEAD_ENV, "fluid_layout", "fluid_clusters")


def fluid_options(args, algorithm):
    """The table options (FLUID_OPTIONS) `algorithm` is built with; None for
    algorithms without a table. Options on the command line go to
    dagfluid_delay if it is listed, else to every table algorithm, which then
    starts from FLUID_UNSET instead of FLUID_PLAIN."""
    if algorithm not in FLUID_TABLE_ALGORITHMS:
        return None
    given = {name: getattr(args, name) for name in FLUID_OPTIONS if getattr(args, name) is not None}
    if algorithm == "dagfluid_delay":
        return {**FLUID_DELAY, **(args.manifest_fluid_delay or {}), **given}
    if not given or "dagfluid_delay" in args.algorithms:
        return dict(FLUID_PLAIN)
    return {**FLUID_UNSET, **given}


def slack_us(text):
    """argparse type of --fluid-slack-us, as build.rs reads it."""
    if text == "max" or (text.isascii() and text.isdigit() and int(text) < 2**32):
        return text
    raise argparse.ArgumentTypeError(f"{text!r} is neither a whole number of microseconds nor max")


def run_build(awkernel_dir, staging_dir, dry_run, algorithm="federated", smt_disable=True, fix_freq=True,
              fluid_pool_cpus=None, exec_mode=DEFAULT_EXEC_MODE, one_shot_timer=False, idle_poll=False,
              perf_delay_secs=DEFAULT_PERF_DELAY_SECS, perf_secs=DEFAULT_PERF_SECS, fluid_overhead=None,
              fluid_layout=None, fluid_clusters=None, fluid_slack=None, dag_pool_cpus=None):
    make_args = ["make", "x86_64", "RELEASE=1"]
    features = [MEASURE_FEATURE]
    algo_feature = ALGO_FEATURES[algorithm]
    if algo_feature:
        features.append(algo_feature)
    # On by default: the real target's BIOS exposes no HT on/off toggle (see
    # kernel_main.rs's own doc comment on the filter), so every trial parks
    # SMT sibling APs unless explicitly asked not to.
    if smt_disable:
        features.append("smt_disable")
    # On by default: pins every CPU to its own HWP guaranteed (base) clock so
    # execution speed doesn't drift with turbo/thermal headroom across trials.
    if fix_freq:
        features.append("fix_freq")
    if EXEC_MODE_FEATURES[exec_mode]:
        features.append(EXEC_MODE_FEATURES[exec_mode])
    if one_shot_timer:
        features.append(ONE_SHOT_TIMER_FEATURE)
    if idle_poll and algorithm.startswith("dagfluid"):
        features.append(IDLE_POLL_FEATURE)
    if features:
        make_args.append(f"EXTRA_FEATURES=--features {','.join(features)}")
    env = {
        **os.environ,
        "RD_GEN_DAGS_DIR": str(staging_dir),
        "AWKERNEL_PERF_DELAY_SECS": str(perf_delay_secs),
        "AWKERNEL_PERF_SECS": str(perf_secs),
    }
    env_desc = (f"RD_GEN_DAGS_DIR={staging_dir} AWKERNEL_PERF_DELAY_SECS={perf_delay_secs} "
                f"AWKERNEL_PERF_SECS={perf_secs}")
    env.pop(DAG_POOL_ENV, None)
    if dag_pool_cpus is not None:
        env[DAG_POOL_ENV] = str(dag_pool_cpus)
        env_desc += f" {DAG_POOL_ENV}={dag_pool_cpus}"
    if fluid_pool_cpus is not None:
        env["RD_GEN_FLUID_POOL_CPUS"] = str(fluid_pool_cpus)
        env_desc += f" RD_GEN_FLUID_POOL_CPUS={fluid_pool_cpus}"
    else:
        # Never let a value from the caller's shell leak into a build that
        # did not ask for one.
        env.pop("RD_GEN_FLUID_POOL_CPUS", None)
    for name, variable in FLUID_OVERHEAD_ENV.items():
        env.pop(variable, None)
        if fluid_overhead is not None:
            env[variable] = str(fluid_overhead[name])
            env_desc += f" {variable}={fluid_overhead[name]}"
    env.pop(FLUID_LAYOUT_ENV, None)
    if fluid_layout is not None:
        env[FLUID_LAYOUT_ENV] = fluid_layout
        env_desc += f" {FLUID_LAYOUT_ENV}={fluid_layout}"
    env.pop(FLUID_CLUSTERS_ENV, None)
    if fluid_clusters is not None:
        env[FLUID_CLUSTERS_ENV] = fluid_clusters
        env_desc += f" {FLUID_CLUSTERS_ENV}={fluid_clusters}"
    env.pop(FLUID_SLACK_ENV, None)
    if fluid_slack is not None:
        env[FLUID_SLACK_ENV] = fluid_slack
        env_desc += f" {FLUID_SLACK_ENV}={fluid_slack}"
    print(f"[build] {env_desc} {' '.join(make_args)}")
    if dry_run:
        return
    subprocess.run(make_args, cwd=awkernel_dir, env=env, check=True)


class MinicomHandle:
    def __init__(self, proc, master_fd, drain_thread):
        self.proc = proc
        self.master_fd = master_fd
        self.drain_thread = drain_thread


def _drain_pty(master_fd, sink_path):
    """Continuously reads the pty master side and discards it (to a file,
    for post-mortem debugging) for as long as minicom is alive. minicom is a
    full-screen terminal app: it redraws its own status line/screen
    periodically even while otherwise idle, and an unread pty has a small
    kernel buffer (same order as a pipe's) -- without something draining it
    for the whole trial, minicom would eventually block trying to write to
    it, same failure mode a pipe would have here."""
    with sink_path.open("wb") as f:
        while True:
            try:
                data = os.read(master_fd, 4096)
            except OSError:
                return
            if not data:
                return
            f.write(data)
            f.flush()


def start_minicom(serial_device, baud, log_path, use_sudo, dry_run):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()
    cmd = (["sudo"] if use_sudo else []) + [
        "minicom", "-D", serial_device, "-b", str(baud), "-C", str(log_path),
    ]
    print(f"[minicom] {' '.join(cmd)}")
    if dry_run:
        return None
    # minicom is a full-screen terminal app (ncurses), not a plain filter:
    # given plain pipes/DEVNULL for its stdio it can't find a controlling
    # terminal / valid TERM, and exits almost immediately (successfully,
    # exit code 0, after printing its own startup banner) *without ever
    # reaching the loop that captures serial data to -C* -- this looks
    # nothing like the permission-error case (which fails loudly with a
    # nonzero exit and an "許可がありません" message) but is just as
    # silent-and-empty a failure for -C's log file. A real pty plus TERM
    # set is what makes it actually run as a background capture process.
    master_fd, slave_fd = pty.openpty()
    env = {**os.environ, "TERM": "xterm"}
    proc = subprocess.Popen(
        cmd, stdin=slave_fd, stdout=slave_fd, stderr=slave_fd,
        env=env, start_new_session=True,
    )
    os.close(slave_fd)  # only the child needs its own dup of this now

    stderr_path = log_path.with_suffix(log_path.suffix + ".minicom_stderr")
    drain_thread = threading.Thread(target=_drain_pty, args=(master_fd, stderr_path), daemon=True)
    drain_thread.start()

    # minicom exits near-instantly on a permission/device/tty error rather
    # than hanging -- catching that here means a whole trial doesn't
    # silently burn its build+reboot+max-wait-secs budget capturing
    # nothing. A real minicom session keeps running past this, so a short
    # grace period is enough to tell the two apart without slowing every
    # trial down noticeably.
    time.sleep(0.5)
    if proc.poll() is not None:
        drain_thread.join(timeout=2)
        output = stderr_path.read_text(errors="replace").strip() if stderr_path.exists() else ""
        os.close(master_fd)
        raise RuntimeError(
            f"minicom exited immediately (code {proc.returncode}): {output!r} -- "
            "if this is a permission error, either `sudo usermod -aG dialout $USER` "
            "and start a new login session, or pass --sudo-minicom; otherwise see "
            "start_minicom's own doc comment (pty/TERM requirement)"
        )
    return MinicomHandle(proc, master_fd, drain_thread)


def stop_minicom(handle):
    if handle is None:
        return
    proc = handle.proc
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    try:
        os.close(handle.master_fd)
    except OSError:
        pass
    handle.drain_thread.join(timeout=2)


class TrialStalled(Exception):
    """The target printed something, then nothing for --stall-secs: Awkernel
    hung (it does not reboot on its own then), so later trials cannot run
    until the target is power-cycled by hand."""


def wait_for_marker_or_timeout(log_path, marker, max_wait_secs, stall_secs=0, poll_interval=2):
    """Wait for `marker` in the growing log. Returns "marker", "stalled" (the
    log grew at least once, then stopped growing for `stall_secs`; 0
    disables this) or "timeout" (`max_wait_secs` overall). The stall clock
    only starts at the first output, since the target's own reboot into PXE
    prints nothing on the serial port for a while."""
    start = time.monotonic()
    deadline = start + max_wait_secs
    last_size = 0
    last_growth = None
    while time.monotonic() < deadline:
        if log_path.exists():
            size = log_path.stat().st_size
            if size != last_size:
                last_size = size
                last_growth = time.monotonic()
                if marker in log_path.read_text(errors="ignore"):
                    return "marker"
            elif stall_secs > 0 and last_growth is not None and time.monotonic() - last_growth >= stall_secs:
                return "stalled"
        time.sleep(poll_interval)
    return "timeout"


def next_trial_id(state):
    return max((r["trial"] for r in state), default=0) + 1


def run_trial_for_algorithm(args, state, boot_cache_path, batch_id, algorithm, selection_info,
                            trial_record=None):
    """One build+boot+capture cycle against the already-staged DAG(s), under
    one admission-policy algorithm. `selection_info` (the DAG selection, made
    once per batch by `run_trial`) is copied into this trial's own state
    record verbatim, alongside `batch_id`/`algorithm`, so every algorithm run
    against the same DAG(s) shares a `dag_selection_batch` value.

    The log file is named after `batch_id`, not a per-run counter: every
    algorithm in one `--algorithms` sweep runs against the identical staged
    DAG(s) (see `run_trial`), so `log/trace_<batch_id>_<algorithm>.log` for
    each algorithm groups the directly comparable runs under one shared
    number (e.g. `trace_211_vfed.log` / `trace_211_laxity.log`), rather than
    each algorithm drifting onto its own trial number. `trial_id` still
    uniquely numbers this run in `state`/`dag_selection.json` (multiple
    algorithms share one `batch_id`, so it alone can't serve as a state
    record's primary key)."""
    trial_id = next_trial_id(state)
    print(f"--- trial {batch_id} (algorithm={algorithm}, smt_disable={args.smt_disable}, fix_freq={args.fix_freq}, "
          f"exec_mode={args.exec_mode}, timer={'one-shot' if args.one_shot_timer else 'periodic'}, idle={'poll' if args.idle_poll else 'hlt'}) ---")

    fluid_pool_cpus = resolve_fluid_pool_cpus(args, algorithm, trial_record)
    fluid = fluid_options(args, algorithm)
    fluid_overhead = {name: fluid[name] for name in FLUID_OVERHEAD_ENV} if fluid else None
    fluid_layout = fluid["fluid_layout"] if fluid else None
    fluid_clusters = fluid["fluid_clusters"] if fluid else None
    fluid_slack = fluid["fluid_slack_us"] if fluid else None
    run_build(
        args.awkernel_dir, args.staging_dir, args.dry_run, algorithm, args.smt_disable, args.fix_freq,
        fluid_pool_cpus, args.exec_mode, args.one_shot_timer, args.idle_poll,
        args.perf_delay_secs, args.perf_secs, fluid_overhead, fluid_layout,
        fluid_clusters, fluid_slack, args.dag_pool_cpus,
    )

    log_path = args.log_dir / f"{args.log_prefix}{batch_id}_{algorithm}.log"
    minicom_handle = start_minicom(args.serial_device, args.baud, log_path, args.sudo_minicom, args.dry_run)
    time.sleep(2)  # let minicom attach to the port before we trigger the reboot

    if args.dry_run:
        boot_entry = "DRY-RUN"
        marker_found = False
        outcome = "dry-run"
    else:
        # The previous reboot (this batch's earlier algorithm, or the
        # previous batch's last one) needs time to actually come back up
        # on its own (see kernel/src/config.rs's AUTO_REBOOT_*) before the
        # ssh commands below can reach it -- no WoL needed to wake it.
        wait_for_ssh(args.host, args.user, args.ssh_wait_secs)
        boot_entry = get_boot_entry(
            args.host, args.user, boot_cache_path, args.rediscover_boot_entry, args.target_os, args.target_mac,
        )
        trigger_reboot_to_pxe(args.host, args.user, args.target_os, boot_entry)
        outcome = wait_for_marker_or_timeout(log_path, args.marker, args.max_wait_secs, args.stall_secs)
        marker_found = outcome == "marker"
        stop_minicom(minicom_handle)

    record = {
        "trial": trial_id,
        "dag_selection_batch": batch_id,
        "algorithm": algorithm,
        "smt_disable": args.smt_disable,
        # None: every worker CPU but the regular-pool one.
        "dag_pool_cpus": args.dag_pool_cpus,
        "fix_freq": args.fix_freq,
        "exec_mode": args.exec_mode,
        "timer_mode": "one-shot" if args.one_shot_timer else "periodic",
        # DAG-Fluid pool CPUs only; every other algorithm halts regardless.
        "idle_mode": "poll" if args.idle_poll and algorithm.startswith("dagfluid") else "hlt",
        "fluid_pool_cpus": fluid_pool_cpus,
        # None: this algorithm has no build-time table.
        "fluid_overhead_us": fluid_overhead,
        "fluid_layout": fluid_layout,
        "fluid_clusters": fluid_clusters,
        "fluid_slack_us": fluid_slack,
        "perf_delay_secs": args.perf_delay_secs,
        "perf_secs": args.perf_secs,
        **selection_info,
        # This algorithm's own offline verdict for the staged set (the
        # shared "offline_accepted" in selection_info is Federated's).
        "offline_accepted_algorithm": (
            offline_verdict(trial_record, algorithm) if trial_record is not None else None
        ),
        "log_file": str(log_path),
        "boot_entry": boot_entry,
        "marker_found": marker_found,
        "outcome": outcome,
        "timestamp": now_iso(),
    }
    state.append(record)
    # A dry run only prints the plan: persisting it would number the next
    # real trials after phantom ones (marker_found false, boot_entry DRY-RUN).
    if not args.dry_run:
        save_json(args.log_dir / "dag_selection.json", state)
    if args.dry_run:
        status = "dry-run, no reboot/wait performed"
    elif marker_found:
        status = "marker found"
    elif outcome == "stalled":
        status = f"stalled: no serial output for {args.stall_secs}s"
    else:
        status = f"timed out after {args.max_wait_secs}s"
    print(f"[trial {batch_id}] done ({status}) -> {log_path}")
    if outcome == "stalled":
        raise TrialStalled(
            f"trial {trial_id} ({algorithm}) stalled: the log stopped growing for {args.stall_secs}s "
            f"without {args.marker!r}; last line: {last_log_line(log_path)!r}"
        )


def last_log_line(log_path):
    try:
        lines = [l.strip() for l in log_path.read_text(errors="ignore").splitlines() if l.strip()]
    except OSError:
        return ""
    return lines[-1][-200:] if lines else ""


def run_trial(args, state, boot_cache_path, trials_jsonl):
    batch_id = max((r.get("dag_selection_batch", 0) for r in state), default=0) + 1
    print(f"=== dag selection {batch_id} ===")

    if trials_jsonl is not None:
        # Distinct lines consumed, not len(matching records): every
        # algorithm run against one line's DAG(s) shares that same
        # "trials_jsonl_line" value now, so counting records would consume
        # the file len(args.algorithms) times too fast.
        consumed = len({r["trials_jsonl_line"] for r in state if "trials_jsonl_line" in r})
        line_idx, trial_record = select_next_group(trials_jsonl, consumed)
        dag_names = trial_record["dags"]
        # theory_vs_reality.rs's records carry their own bin directory
        # (--pool-dir is one shared directory, doesn't apply); fall back to
        # --pool-dir for the removed acceptance_ratio.rs's single-shared-pool
        # schema, which has no "dags_dir" field at all.
        dags_dir = Path(trial_record["dags_dir"]) if "dags_dir" in trial_record else args.pool_dir
        stage_group(dags_dir, dag_names, args.staging_dir)
        print(f"[dag] staged group #{line_idx + 1} (u_norm={trial_record.get('u_norm')}) "
              f"from {dags_dir}: {', '.join(dag_names)}")
        selection_info = {
            "trials_jsonl_line": line_idx,
            "dag_files": dag_names,
            "dags_dir": str(dags_dir),
            "u_norm": trial_record.get("u_norm"),
            "offline_trial": trial_record.get("trial"),
            "offline_accepted": trial_record.get("accepted", trial_record.get("federated_accepted")),
        }
    else:
        trial_record = None
        dag_src = select_next_dag(args.pool_dir, {r["dag_file"] for r in state if "dag_file" in r})
        stage_dag(dag_src, args.staging_dir)
        print(f"[dag] selected {dag_src.name}")
        selection_info = {"dag_file": dag_src.name, "dag_pool_path": str(dag_src)}

    algorithms = args.algorithms
    if trial_record is not None and not args.include_rejected:
        # Each algorithm only runs sets it accepts itself.
        algorithms = [a for a in algorithms if offline_verdict(trial_record, a) is not False]
        skipped = [a for a in args.algorithms if a not in algorithms]
        if skipped:
            print(f"[dag] rejected offline, not booted: {', '.join(skipped)}")
    for i, algorithm in enumerate(algorithms):
        run_trial_for_algorithm(
            args, state, boot_cache_path, batch_id, algorithm, selection_info, trial_record,
        )
        is_last = i == len(algorithms) - 1
        if not args.dry_run and not is_last and args.trial_interval_secs > 0:
            print(f"[wait] pausing {args.trial_interval_secs}s before the next algorithm")
            time.sleep(args.trial_interval_secs)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=1, help="number of trial cycles to run (default: 1)")
    p.add_argument("--awkernel-dir", type=Path, default=DEFAULT_AWKERNEL_DIR)
    p.add_argument("--pool-dir", type=Path, default=DEFAULT_POOL_DIR, help="RD-Gen DAG pool to draw from")
    p.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR,
                   help="scratch dir the selected DAG(s) are copied into; pointed at via RD_GEN_DAGS_DIR")
    p.add_argument("--trials-jsonl", type=Path, default=None,
                   help="group-of-8 mode: consume theory_vs_reality.rs's per-trial JSONL top to "
                        "bottom instead of picking single DAGs from --pool-dir (see module docstring)")
    p.add_argument("--algorithms", default="federated",
                   help="comma-separated admission policies (rd_gen_to_dags's build-time cargo "
                        f"feature, see build_dag.rs), choices: {', '.join(ALGO_FEATURES)} "
                        "(default: federated). Each DAG selection is built and booted once per "
                        "algorithm listed here, in order, before moving on to the next selection "
                        "-- so --trials N means N DAG selections, not N real-machine runs; the "
                        "actual run count is N * len(algorithms), less the sets an algorithm "
                        "rejects offline (--trials-jsonl, unless --include-rejected). "
                        "dagfluid_node: DAG-Fluid without delays on one pool; dagfluid_delay: with "
                        "the delays and clusters the manifest was judged with")
    p.add_argument("--host", default="192.168.10.10")
    p.add_argument("--user", default="awkernel")
    p.add_argument("--target-os", choices=["windows", "linux"], default="windows",
                    help="which one-shot-PXE-boot mechanism to drive over ssh: bcdedit+shutdown "
                         "(windows) or efibootmgr+reboot (linux)")
    p.add_argument("--target-mac", default="40:c2:ba:a8:5f:f9",
                    help="target's PXE NIC MAC: identifies the right `efibootmgr -v` entry on "
                         "--target-os linux")
    p.add_argument("--trial-interval-secs", type=int, default=30,
                    help="pause between trials, on top of --ssh-wait-secs, so the target's "
                         "own AUTO_REBOOT_SECS has time to actually fire before the next "
                         "bootsequence is set -- too short a gap can race this trial's "
                         "reboot against the previous one's")
    p.add_argument("--serial-device", default="/dev/ttyUSB0")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--sudo-minicom", action="store_true", help="run minicom under sudo (default: off; relies on dialout group membership)")
    p.add_argument("--log-dir", type=Path, default=None,
                   help="where trace logs and dag_selection.json go (default: <manifest dir>/real_machine "
                        "with --trials-jsonl, else <results root>/<timestamp>_pool; results root = "
                        "$AWKERNEL_TRIALS_DIR or ~/ws/awkernel_script/rd_gen_trials)")
    p.add_argument("--log-prefix", default="trace_")
    p.add_argument("--marker", default="PERF_END",
                   help="string that marks the end of the measurement output in the growing log "
                        "(default: PERF_END, printed after the timeline's TRACE_END)")
    p.add_argument("--perf-delay-secs", type=int, default=DEFAULT_PERF_DELAY_SECS,
                   help="seconds after boot before recording starts (AWKERNEL_PERF_DELAY_SECS at build "
                        f"time, default: {DEFAULT_PERF_DELAY_SECS})")
    p.add_argument("--perf-secs", type=int, default=DEFAULT_PERF_SECS,
                   help="length of the recording window in seconds (AWKERNEL_PERF_SECS at build time, "
                        f"default: {DEFAULT_PERF_SECS})")
    p.add_argument("--stall-secs", type=int, default=120,
                   help="give up on a trial once the target has printed something and then nothing "
                        "for this many seconds (Awkernel hung), record it as outcome=stalled and stop "
                        "the run, since the hung target has to be power-cycled by hand; 0 disables "
                        "(default: 120)")
    p.add_argument("--max-wait-secs", type=int, default=50000,
                    help="hard cap per trial while waiting for the marker -- keep above "
                         "kernel/src/config.rs's AUTO_REBOOT_SECS (currently 50000s) plus some "
                         "PXE-boot overhead, since a cap shorter than that can move on to the "
                         "next trial before a large report finishes printing, "
                         "truncating it")
    p.add_argument("--ssh-wait-secs", type=int, default=360,
                    help="how long to wait for the target to come back up before a trial -- "
                         "if a trial's trace finished well before AUTO_REBOOT_SECS fires, this "
                         "is what actually absorbs the wait until the target reboots back to "
                         "its normal OS on its own, so keep it above AUTO_REBOOT_SECS too")
    p.add_argument("--rediscover-boot-entry", action="store_true", help="force re-querying bcdedit instead of using the cached GUID")
    p.add_argument("--include-rejected", action="store_true",
                    help="--trials-jsonl mode only: also boot REJECTed records (default: ACCEPTed "
                         "only), e.g. to spot-check that a REJECTed set really fails admission "
                         "on real hardware too")
    p.add_argument("--fluid-pool-cpus", type=int, default=None,
                    help="dagfluid/dagfluid_node only: DAG-pool CPU count the build-time switch "
                         "table is planned for (RD_GEN_FLUID_POOL_CPUS) -- the target's worker "
                         "CPUs minus the regular-pool CPU, e.g. 14 on 16 CPUs. Default: the "
                         "--trials-jsonl record's real_cores; required in single-DAG mode. A "
                         "value that differs from the target's actual pool makes the kernel "
                         "run no DAG")
    for term, what in (
        ("edge", "from a node's end until its successors are ready (DAGs planned in segments only)"),
        ("node", "per node and job: CPU time beyond its execution time, plus handing the CPU over to it"),
        ("slot", "per slot: from its scheduled start until its node runs"),
    ):
        p.add_argument(f"--fluid-{term}-us", type=float, default=None, metavar="US",
                       help=f"dagfluid* with a table only: microseconds the build-time switch table leaves "
                            f"room for, {what} (RD_GEN_FLUID_{term.upper()}_US). Default: the manifest's for "
                            f"dagfluid_delay, else 0. All --fluid-* options but --fluid-pool-cpus go to "
                            f"dagfluid_delay if it is listed; dagfluid/dagfluid_node then keep their defaults")
    p.add_argument("--fluid-layout", choices=FLUID_LAYOUTS, default=None,
                   help="dagfluid/dagfluid_node only: where the build-time switch table puts the threads of "
                        "each deadline partition. wrap: DP-Wrap in a fixed order; keep_cpu: a thread stays on "
                        "its CPU where possible, for fewer switches (same admission test). Default: "
                        "keep_cpu; wrap if another --fluid-* option is given for dagfluid/dagfluid_node")
    p.add_argument("--fluid-clusters", choices=FLUID_CLUSTERS, default=None,
                   help="dagfluid/dagfluid_node only: per_dag gives each DAG CPUs of its own and runs DAG-Fluid "
                        "inside them; grouped does the same, but lets DAGs share a cluster where per_dag does not "
                        "fit into the pool. If that does not fit either, the DAGs share the pool as with none "
                        "(the build and the kernel log say which). Default: the manifest's for dagfluid_delay, "
                        "else none")
    p.add_argument("--fluid-slack-us", type=slack_us, default=None, metavar="US|max",
                   help="dagfluid/dagfluid_node only: plan each DAG to finish up to this many microseconds before "
                        "its deadline, as far as its CPUs allow; max: as early as possible. No task set is rejected "
                        "for it, and misses are still judged by the deadline itself (RD_GEN_FLUID_SLACK_US). "
                        "Default: 2000 for dagfluid_delay, 10000 for dagfluid/dagfluid_node; 0 if another "
                        "--fluid-* option is given for the latter two")
    p.add_argument("--dag-pool-cpus", type=int, default=None,
                   help="run DAGs on CPUs 1 to this many only (AWKERNEL_DAG_POOL_CPUS); the other workers but "
                        "the regular-pool CPU stay idle. Default: 7, the P-cores, for an S2 manifest, else all "
                        "workers but the regular-pool CPU")
    p.add_argument("--no-smt-disable", action="store_true",
                    help="build without the kernel's smt_disable feature, i.e. leave HT sibling "
                         "APs woken (default: smt_disable is on -- the target's BIOS has no HT "
                         "toggle, see kernel_main.rs's own doc comment on the filter)")
    p.add_argument("--no-fix-freq", action="store_true",
                    help="build without the kernel's fix_freq feature, i.e. leave CPU frequency "
                         "under firmware control including turbo (default: fix_freq is on)")
    p.add_argument("--exec-mode", choices=sorted(EXEC_MODE_FEATURES), default=DEFAULT_EXEC_MODE,
                   help="how a node's execution time is realized: cpu_time (default) runs until the node "
                        "has been on a CPU for its specified time (adds the rd_gen_cpu_time feature), so it "
                        "uses exactly its WCET; busy_work does the calibrated amount of work, so the time "
                        "follows the core's speed. The log directory stays per mode so the two never mix: "
                        "cpu_time trials go to real_machine_cpu_time/, busy_work trials to real_machine/")
    p.add_argument("--one-shot-timer", action="store_true",
                   help="build with the fully_one_shot_timer feature: arm the x86 LAPIC timer in one-shot mode "
                        "instead of the default periodic mode. These trials go to real_machine*_oneshot/ by "
                        "default so they never mix with periodic ones")
    p.add_argument("--idle-poll", action="store_true",
                   help="dagfluid* only: build with the rd_gen_dagfluid_idle_poll feature, so the DAG-Fluid "
                        "pool CPUs idle by polling instead of hlt (no IPI or hlt exit on wake-up). These "
                        "trials go to real_machine*_idlepoll/ by default so they never mix with hlt ones")
    p.add_argument("--dry-run", action="store_true", help="print planned actions without touching the network/build/serial port")
    args = p.parse_args()
    args.smt_disable = not args.no_smt_disable
    args.fix_freq = not args.no_fix_freq
    args.manifest_fluid_delay = None
    if args.trials_jsonl is not None:
        apply_manifest_config(p, args)
    if args.dag_pool_cpus is not None and args.dag_pool_cpus < 1:
        p.error("--dag-pool-cpus: must be at least 1")
    if args.log_dir is None:
        # One directory per execution mode and timer mode, so analyze_trials.py
        # never mixes them.
        suffix = "" if args.exec_mode == "busy_work" else f"_{args.exec_mode}"
        if args.one_shot_timer:
            suffix += "_oneshot"
        if args.idle_poll:
            suffix += "_idlepoll"
        if args.trials_jsonl is not None:
            args.log_dir = args.trials_jsonl.expanduser().resolve().parent / f"real_machine{suffix}"
        else:
            root = Path(os.environ.get("AWKERNEL_TRIALS_DIR") or DEFAULT_TRIALS_ROOT)
            args.log_dir = root / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_pool{suffix}"
    args.algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    unknown = [a for a in args.algorithms if a not in ALGO_FEATURES]
    if unknown:
        p.error(f"--algorithms: unknown algorithm(s) {unknown}; choices: {', '.join(ALGO_FEATURES)}")
    if not args.algorithms:
        p.error("--algorithms: must list at least one algorithm")
    if args.fluid_pool_cpus is not None and args.fluid_pool_cpus < 1:
        p.error("--fluid-pool-cpus: must be at least 1")
    overheads = [getattr(args, name) for name in FLUID_OVERHEAD_ENV]
    if not all(0 <= us <= 1_000_000 for us in overheads if us is not None):
        p.error("--fluid-edge-us/--fluid-node-us/--fluid-slot-us: must be 0 to 1000000")
    if (any(getattr(args, name) is not None for name in FLUID_OPTIONS)
            and not FLUID_TABLE_ALGORITHMS.intersection(args.algorithms)):
        p.error(f"--fluid-* options need one of --algorithms {', '.join(sorted(FLUID_TABLE_ALGORITHMS))}")
    if "dagfluid_delay" in args.algorithms:
        options = fluid_options(args, "dagfluid_delay")
        if not any(options[name] for name in FLUID_OVERHEAD_ENV):
            p.error("--algorithms dagfluid_delay: no delays; draw the manifest with theory_vs_reality "
                    "--fluid-delay, or give --fluid-edge-us/--fluid-node-us/--fluid-slot-us")
        if args.trials_jsonl is not None and not args.include_rejected:
            judged = args.manifest_fluid_delay
            if judged is None:
                p.error("--algorithms dagfluid_delay: the manifest has no verdict with delays; draw it with "
                        "theory_vs_reality --fluid-delay, or pass --include-rejected")
            differing = [n for n in FLUID_VERDICT_OPTIONS if options[n] != judged[n]]
            if differing:
                p.error(f"--algorithms dagfluid_delay: {', '.join(differing)} differ from what the manifest "
                        "was judged with; draw a new manifest, or pass --include-rejected")
    if (args.trials_jsonl is None and args.fluid_pool_cpus is None
            and FLUID_TABLE_ALGORITHMS.intersection(args.algorithms)):
        p.error("--algorithms dagfluid/dagfluid_node/dagfluid_delay without --trials-jsonl needs --fluid-pool-cpus")
    return args


def apply_manifest_config(parser, args):
    """Match the build to the evaluation configuration theory_vs_reality.rs
    recorded in `<manifest>.params.json` (`config`, `smt_disable`): S0 (HT on)
    builds without smt_disable, S1 with it, and S2 with it and the DAG pool on
    the P-cores only (the first real_cores workers). Also read the delays the
    dagfluid_delay verdicts were made with (`fluid_delay`). Manifests without a
    record keep the flags as given."""
    params_path = Path(str(args.trials_jsonl.expanduser()) + ".params.json")
    if not params_path.exists():
        return
    params = load_json(params_path, {})
    config = params.get("config")
    delay = params.get("fluid_delay")
    if delay:
        args.manifest_fluid_delay = {
            **{name: float(delay[name.removeprefix("fluid_")]) for name in FLUID_OVERHEAD_ENV},
            "fluid_layout": delay["layout"],
            "fluid_clusters": delay["clusters"],
        }
    if config == "S2-Ponly" and args.dag_pool_cpus is None:
        args.dag_pool_cpus = int(params["real_cores"])
    want = params.get("smt_disable")
    if want is None:
        return
    if args.no_smt_disable and want:
        parser.error(f"{params_path}: configuration {config} needs smt_disable, but --no-smt-disable was given")
    args.smt_disable = bool(want)
    print(f"[config] {config} (from {params_path.name}): smt_disable={args.smt_disable}, "
          f"real_cores={params.get('real_cores')}, dag_pool_cpus={args.dag_pool_cpus or 'all'}")


def check_pxe_server():
    """Fail fast if dnsmasq (DHCP+TFTP for PXE) is not running.

    With `bind-interfaces`, dnsmasq exits at boot when the direct-link NIC is
    unplugged and never comes back; scripts/pxe_host_setup.sh switches it to
    `bind-dynamic` so it survives cable unplug/replug.
    """
    if shutil.which("systemctl") is None:
        return
    state = subprocess.run(
        ["systemctl", "is-active", "dnsmasq"], capture_output=True, text=True, check=False,
    ).stdout.strip()
    if state != "active":
        sys.exit(
            f"[pxe] dnsmasq is {state or 'unknown'}; the target cannot PXE boot.\n"
            "      Plug in the LAN cable, then `sudo systemctl restart dnsmasq`.\n"
            "      To stop this recurring, run scripts/pxe_host_setup.sh once."
        )


def main():
    args = parse_args()
    if not args.dry_run:
        check_pxe_server()
    state_path = args.log_dir / "dag_selection.json"
    print(f"[log] trace logs and dag_selection.json go to {args.log_dir}")
    boot_cache_path = BOOT_CACHE_PATH
    legacy_boot_cache = args.awkernel_dir / "log" / "real_machine_boot_entry.json"
    if not boot_cache_path.exists() and legacy_boot_cache.exists() and not args.dry_run:
        # Carry over the entry cached by older versions under <awkernel-dir>/log.
        save_json(boot_cache_path, load_json(legacy_boot_cache, {}))
    state = load_json(state_path, [])
    trials_jsonl = (
        load_trials_jsonl(args.trials_jsonl, args.include_rejected, args.algorithms)
        if args.trials_jsonl is not None
        else None
    )

    for i in range(args.trials):
        try:
            run_trial(args, state, boot_cache_path, trials_jsonl)
        except TrialStalled as e:
            print(f"[stalled] {e}", file=sys.stderr)
            print("[stalled] the target is hung inside Awkernel and will not come back by itself:\n"
                  "          power it off and on by hand (it boots the normal OS; the one-shot PXE\n"
                  "          entry is used up), then rerun the same command to continue with the\n"
                  "          next trial. The stalled trial is recorded in dag_selection.json.",
                  file=sys.stderr)
            sys.exit(3)
        except Exception as e:  # noqa: BLE001 -- surface any failure and stop the loop rather than burn through trials blind
            # str(CalledProcessError) is just "Command '[...]' returned
            # non-zero exit status N" -- the actual reason (e.g. sudo's own
            # stderr) is a separate attribute and gets silently dropped
            # unless printed explicitly, which then requires reproducing
            # the failing command by hand just to see it.
            detail = getattr(e, "stderr", None)
            print(f"[abort] {e}" + (f"\n{detail.strip()}" if detail else ""), file=sys.stderr)
            sys.exit(1)
        if not args.dry_run and i < args.trials - 1 and args.trial_interval_secs > 0:
            print(f"[wait] pausing {args.trial_interval_secs}s before the next dag selection")
            time.sleep(args.trial_interval_secs)


if __name__ == "__main__":
    main()
