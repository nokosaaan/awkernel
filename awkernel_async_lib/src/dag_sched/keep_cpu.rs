//! A DP-Wrap layout with fewer switches: inside each Deadline Partition a
//! thread stays on the CPU it was already running on.
//!
//! DP-Fair only fixes how much of a DP each thread gets (`rate * length`),
//! never where or in which order, and McNaughton's wrap accepts the threads
//! in any order. This layout uses that freedom; amounts, admission test and
//! guarantee are those of `dp_wrap::wrap_blocks`:
//!
//! 1. The thread a CPU ran last goes first on that CPU, so the DP boundary
//!    is no switch.
//! 2. The others go where they fit without being split (best fit, longest
//!    first).
//! 3. Only if one does not fit, the DP is wrapped: threads that need a whole
//!    CPU get one of their own (their previous one if possible), the rest is
//!    wrapped over the other CPUs, the previously running ones first.
//! 4. A CPU that ended the last DP idle starts this one idle, which joins
//!    the two idle times. Not if one of its threads is due at the DP's end:
//!    then the idle time stays behind the work, where it absorbs a delay.

use crate::scheduler::dp_wrap::{switch_table::NodeSlot, wrap_blocks};
use alloc::{vec, vec::Vec};

/// Fractions of a DP closer than this are equal (`wrap_blocks` works in
/// `f64` too).
const EPSILON: f64 = 1e-9;

/// Whose slot it is: the DAG, and the node if slots are per node.
pub type Owner = (u32, Option<NodeSlot>);

/// One thread's share of a DP.
#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub owner: Owner,
    /// Fraction of the DP, at most 1.
    pub density: f64,
    /// Its segment ends with this DP.
    pub due: bool,
}

/// One CPU's blocks in time order: (index of the block, start, end), as
/// fractions of the DP.
pub type Chunk = Vec<(usize, f64, f64)>;

/// What each CPU did at the end of the previous DP.
#[derive(Debug, Clone, Default)]
pub struct KeepCpu {
    cpus: Vec<Last>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Last {
    /// The last thread it ran.
    owner: Option<Owner>,
    /// It ended the DP idle.
    idle: bool,
}

/// One CPU while the DP is being filled.
#[derive(Debug, Clone)]
struct Fill {
    blocks: Vec<(usize, f64)>,
    free: f64,
    due: bool,
}

impl Fill {
    fn push(&mut self, index: usize, block: &Block) {
        self.blocks.push((index, block.density));
        self.free -= block.density;
        self.due |= block.due;
    }

    fn chunk(&self, idle_first: bool) -> Chunk {
        let mut at = if idle_first && !self.due {
            self.free.max(0.0)
        } else {
            0.0
        };
        self.blocks
            .iter()
            .map(|&(index, density)| {
                let start = at;
                at = (at + density).min(1.0);
                (index, start, at)
            })
            .collect()
    }
}

impl KeepCpu {
    /// Lay `blocks` out on `num_cpus` CPUs for the DP that follows the one
    /// laid out last. The densities must add up to at most `num_cpus`, as
    /// for `wrap_blocks`.
    pub fn lay_out(&mut self, blocks: &[Block], num_cpus: usize) -> Vec<Chunk> {
        self.cpus.resize(num_cpus, Last::default());
        let kept = self.kept_blocks(blocks);
        let mut rest: Vec<(usize, &Block)> = blocks
            .iter()
            .enumerate()
            .filter(|(index, block)| block.density > EPSILON && !kept.contains(&Some(*index)))
            .collect();
        rest.sort_by(|(_, a), (_, b)| b.density.total_cmp(&a.density));

        let chunks = self
            .without_splits(blocks, &kept, &rest)
            .unwrap_or_else(|| wrap_rest(blocks, &kept, &rest));

        for (last, chunk) in self.cpus.iter_mut().zip(&chunks) {
            match chunk.last() {
                Some(&(index, _, end)) => {
                    last.owner = blocks.get(index).map(|block| block.owner);
                    last.idle = end < 1.0 - EPSILON;
                }
                None => last.idle = true,
            }
        }
        chunks
    }

    /// For each CPU, the block of the thread it ran last. A thread that ran
    /// on several CPUs stays where it ran most recently.
    fn kept_blocks(&self, blocks: &[Block]) -> Vec<Option<usize>> {
        let mut kept: Vec<Option<usize>> = vec![None; self.cpus.len()];
        for idle in [false, true] {
            for (cpu, last) in self.cpus.iter().enumerate() {
                if last.idle != idle || last.owner.is_none() {
                    continue;
                }
                let block = blocks.iter().enumerate().position(|(index, block)| {
                    Some(block.owner) == last.owner
                        && block.density > EPSILON
                        && !kept.contains(&Some(index))
                });
                if let Some(slot) = kept.get_mut(cpu) {
                    *slot = block;
                }
            }
        }
        kept
    }

    /// Steps 1, 2 and 4; `None` if a thread would have to be split.
    fn without_splits(
        &self,
        blocks: &[Block],
        kept: &[Option<usize>],
        rest: &[(usize, &Block)],
    ) -> Option<Vec<Chunk>> {
        let mut fills = vec![
            Fill {
                blocks: Vec::new(),
                free: 1.0,
                due: false,
            };
            kept.len()
        ];
        for (fill, index) in fills.iter_mut().zip(kept) {
            if let Some((index, block)) = index.and_then(|i| Some((i, blocks.get(i)?))) {
                fill.push(index, block);
            }
        }
        for &(index, block) in rest {
            fills
                .iter_mut()
                .filter(|fill| fill.free >= block.density - EPSILON)
                .min_by(|a, b| a.free.total_cmp(&b.free))?
                .push(index, block);
        }
        Some(
            fills
                .iter()
                .zip(&self.cpus)
                .map(|(fill, last)| fill.chunk(last.idle))
                .collect(),
        )
    }
}

/// Step 3.
fn wrap_rest(blocks: &[Block], kept: &[Option<usize>], rest: &[(usize, &Block)]) -> Vec<Chunk> {
    let density = |index: usize| blocks.get(index).map_or(0.0, |block| block.density);
    let is_full = |index: usize| density(index) >= 1.0 - EPSILON;
    let mut chunks: Vec<Option<Chunk>> = kept
        .iter()
        .map(|index| {
            index
                .filter(|&index| is_full(index))
                .map(|index| vec![(index, 0.0, 1.0)])
        })
        .collect();

    // Whole-CPU threads that ran nowhere: rather on a CPU that continues
    // nothing.
    let mut wrapped: Vec<(usize, f64)> = kept
        .iter()
        .flatten()
        .filter(|&&index| !is_full(index))
        .map(|&index| (index, density(index)))
        .collect();
    for &(index, block) in rest {
        let place = is_full(index)
            .then(|| {
                chunks
                    .iter_mut()
                    .zip(kept)
                    .filter(|(chunk, _)| chunk.is_none())
                    .min_by_key(|(_, kept)| kept.is_some())
            })
            .flatten();
        match place {
            Some((chunk, _)) => *chunk = Some(vec![(index, 0.0, 1.0)]),
            None => wrapped.push((index, block.density)),
        }
    }

    let open = chunks.iter().filter(|chunk| chunk.is_none()).count();
    let mut wraps = wrap_blocks(&wrapped, open);
    // Which CPU takes which part of the wrap is free: the one that ran a
    // part's first thread continues it.
    for (chunk, kept) in chunks.iter_mut().zip(kept) {
        if chunk.is_some() || kept.is_none() {
            continue;
        }
        let part = wraps
            .iter()
            .position(|part| part.first().map(|&(index, _, _)| index) == *kept);
        if let Some(part) = part {
            *chunk = Some(wraps.swap_remove(part));
        }
    }
    let mut wraps = wraps.into_iter();
    chunks
        .into_iter()
        .map(|chunk| chunk.or_else(|| wraps.next()).unwrap_or_default())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(dag: u32, density: f64) -> Block {
        Block {
            owner: (dag, None),
            density,
            due: false,
        }
    }

    /// Every thread gets its density, no CPU overlaps, no thread runs on two
    /// CPUs at once.
    fn check(blocks: &[Block], chunks: &[Chunk]) {
        let mut parts: Vec<Vec<(f64, f64)>> = vec![Vec::new(); blocks.len()];
        for chunk in chunks {
            let mut at = 0.0;
            for &(index, start, end) in chunk {
                assert!(start >= at - 1e-7 && end <= 1.0 + 1e-7, "{chunks:?}");
                at = end;
                parts[index].push((start, end));
            }
        }
        for (block, mut parts) in blocks.iter().zip(parts) {
            let sum: f64 = parts.iter().map(|(s, e)| e - s).sum();
            assert!((sum - block.density).abs() < 1e-6, "{block:?} {parts:?}");
            parts.sort_by(|a, b| a.0.total_cmp(&b.0));
            assert!(parts.windows(2).all(|w| w[0].1 <= w[1].0 + 1e-7));
        }
    }

    fn first(chunks: &[Chunk], blocks: &[Block], cpu: usize) -> Option<u32> {
        chunks[cpu].first().map(|&(i, _, _)| blocks[i].owner.0)
    }

    #[test]
    fn a_running_thread_stays_whatever_the_order_of_the_blocks() {
        let mut keep = KeepCpu::default();
        let one = [b(1, 0.9), b(2, 0.8), b(3, 0.7)];
        let chunks = keep.lay_out(&one, 3);
        check(&one, &chunks);
        let ran: Vec<_> = (0..3).map(|cpu| first(&chunks, &one, cpu)).collect();
        let two = [b(3, 0.7), b(1, 0.9), b(2, 0.8)];
        let chunks = keep.lay_out(&two, 3);
        check(&two, &chunks);
        for (cpu, ran) in ran.iter().enumerate() {
            assert_eq!(first(&chunks, &two, cpu), *ran);
        }
    }

    #[test]
    fn idle_times_join_unless_a_thread_is_due() {
        let mut keep = KeepCpu::default();
        keep.lay_out(&[b(1, 0.6)], 1);
        // Idle at the end, so idle first now ...
        assert_eq!(keep.lay_out(&[b(1, 0.6)], 1), [[(0, 0.4, 1.0)]]);
        // ... and the thread runs on into the next DP.
        assert_eq!(keep.lay_out(&[b(1, 0.6)], 1), [[(0, 0.0, 0.6)]]);
        let due = Block {
            due: true,
            ..b(1, 0.6)
        };
        assert_eq!(keep.lay_out(&[due], 1), [[(0, 0.0, 0.6)]]);
    }

    #[test]
    fn a_whole_cpu_thread_is_never_split() {
        let mut keep = KeepCpu::default();
        let blocks = [b(1, 0.6), b(2, 0.6), b(3, 1.0), b(4, 0.6)];
        for _ in 0..3 {
            let chunks = keep.lay_out(&blocks, 3);
            check(&blocks, &chunks);
            assert!(chunks.contains(&vec![(2, 0.0, 1.0)]));
        }
    }

    #[test]
    fn full_and_overfull_pools_keep_every_amount() {
        // A deterministic mix of task counts and densities, always exactly
        // or nearly `m` in total, with owners coming and going, including
        // several threads of one owner (per-DAG slots).
        let mut keep = KeepCpu::default();
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for round in 0..2000 {
            let m = 1 + round % 5;
            let mut left = m as f64;
            let mut blocks = Vec::new();
            while left > 1e-6 && blocks.len() < 20 {
                let density = if next() < 0.2 { 1.0 } else { next() }.min(left);
                left -= density;
                blocks.push(Block {
                    due: next() < 0.3,
                    ..b((next() * 8.0) as u32, density)
                });
            }
            let chunks = keep.lay_out(&blocks, m);
            assert_eq!(chunks.len(), m);
            check(&blocks, &chunks);
        }
    }

    #[test]
    fn no_cpus_and_no_blocks() {
        let mut keep = KeepCpu::default();
        assert!(keep.lay_out(&[], 0).is_empty());
        assert_eq!(keep.lay_out(&[], 2), [Chunk::new(), Chunk::new()]);
    }
}
