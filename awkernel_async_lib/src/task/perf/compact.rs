//! Compact delta encoding for `perf::timeline` (`TRACE_EVZ`) serial dumps.
//!
//! Format consumed by `awkernel_script/trace_view/trace_log.py`:
//! ```text
//! TRACE_EVZ,<cpu>
//! e<task_id><S|E><tsc delta>[,<period_index|->]
//! ```
//! Deltas are lowercase hex relative to the previous record on the same CPU,
//! prefixed with `~` when negative.

use alloc::string::String;
use core::fmt::Write;

/// Append `to - from` as signed hex (`~` prefix when negative).
pub(super) fn push_delta(out: &mut String, from: u64, to: u64) {
    if to >= from {
        let _ = write!(out, "{:x}", to - from);
    } else {
        let _ = write!(out, "~{:x}", from - to);
    }
}

/// Encoder for one CPU's `TRACE_EV` records.
#[derive(Default)]
pub(super) struct EvEncoder {
    prev_tsc: u64,
    prev_period: Option<Option<u32>>,
}

impl EvEncoder {
    /// Append one encoded event line.
    ///
    /// `period` is `None` when no period field is emitted, or `Some(p)` where
    /// `Some(None)` encodes as `,-`.
    pub(super) fn push(
        &mut self,
        out: &mut String,
        task_id: u32,
        kind: char,
        tsc: u64,
        period: Option<Option<u32>>,
    ) {
        let _ = write!(out, "e{task_id}{kind}");
        push_delta(out, self.prev_tsc, tsc);
        self.prev_tsc = tsc;
        if let Some(p) = period {
            if self.prev_period != Some(p) {
                match p {
                    Some(p) => {
                        let _ = write!(out, ",{p}");
                    }
                    None => out.push_str(",-"),
                }
                self.prev_period = Some(p);
            }
        }
        out.push('\n');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ev_deltas_and_period() {
        let mut enc = EvEncoder::default();
        let mut out = String::new();
        enc.push(&mut out, 11, 'S', 50701689519, Some(Some(4)));
        enc.push(&mut out, 11, 'E', 50701802776, Some(Some(4)));
        enc.push(&mut out, 12, 'S', 50701802000, Some(None));
        enc.push(&mut out, 12, 'E', 50701803000, Some(None));
        assert_eq!(out, "e11Sbce0e62af,4\ne11E1ba69\ne12S~308,-\ne12E3e8\n");
    }

    #[test]
    fn ev_without_period_field() {
        let mut enc = EvEncoder::default();
        let mut out = String::new();
        enc.push(&mut out, 3, 'S', 16, None);
        enc.push(&mut out, 3, 'E', 32, None);
        assert_eq!(out, "e3S10\ne3E10\n");
    }
}
