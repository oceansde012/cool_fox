//! Opt-in counts of skipped GPU work, keyed by reason and the title shaders.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{LazyLock, Mutex};

use crate::pipeline::Shader;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) enum Reason {
    NoHostPipelineWave64,
    NoHostPipelineOther,
    PipelineBeingMade,
    PipelineFailed,
    BvhBuilderOff,
    DispatchWithGraphicsPipeline,
    BindFailed,
    NoFreeSlots,
    NoViewHeapTitleMemory,
    NoViewHeapRootSrv,
    NoViewHeapRootUav,
    RootUavNothing,
    MeshGroupsCut,
}

// Unset, zero and invalid values disable counting. "1" selects ten seconds.
static INTERVAL: LazyLock<Option<u64>> = LazyLock::new(|| {
    match std::env::var("VICTORY_DROP_STATS").ok()?.trim().parse::<u64>().ok()? {
        0 => None,
        1 => Some(10),
        seconds => Some(seconds),
    }
});

#[inline]
pub(crate) fn on() -> bool {
    INTERVAL.is_some()
}

type Key = (Reason, Box<str>, Option<[u8; 16]>);

#[derive(Default)]
struct Counts {
    since_last: u64,
    total: u64,
}

#[derive(Default)]
struct Stats {
    counts: HashMap<Key, Counts>,
    last: u64,
    total: u64,
}

static STATS: LazyLock<Mutex<Stats>> = LazyLock::new(|| Mutex::new(Stats::default()));

// Call only when enabled. A pipeline-wide reason uses the hashes of all
// its stages, as in the existing pipeline diagnostics.
pub(crate) fn pipeline(reason: Reason, shaders: &[std::sync::Arc<Shader>]) {
    match shaders {
        [] => record(reason, "-", None, false),
        [only] => shader(reason, only),
        multiple => {
            let hashes: Vec<_> = multiple.iter().map(|s| s.hash.as_str()).collect();
            record(reason, &hashes.join("+"), None, false);
        }
    }
}

pub(crate) fn shader(reason: Reason, shader: &Shader) {
    record(reason, &shader.hash, shader.drop_stats_digest(), false);
}

#[inline]
pub(crate) fn bind_failure(reason: Reason, shader: &Shader, compute: bool) {
    if on() {
        record(reason, &shader.hash, shader.drop_stats_digest(), compute);
    }
}

fn record(reason: Reason, hash: &str, digest: Option<[u8; 16]>, dispatch_bind_failed: bool) {
    let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
    stats.total += 1;
    // Count the dispatch's failed bind in the same interval as its cause.
    let aggregate = dispatch_bind_failed && reason != Reason::BindFailed;
    for reason in [Some(reason), aggregate.then_some(Reason::BindFailed)].into_iter().flatten() {
        let counts = stats.counts.entry((reason, hash.into(), digest)).or_default();
        counts.since_last += 1;
        counts.total += 1;
    }
}

pub(crate) fn tick() {
    let Some(interval) = *INTERVAL else { return };
    let seconds = crate::host::now_ms() / 1000;
    let (total, rows) = {
        let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
        if seconds.saturating_sub(stats.last) < interval {
            return;
        }
        stats.last = seconds;
        let rows = stats
            .counts
            .iter_mut()
            .filter_map(|(key, counts)| {
                let since_last = std::mem::take(&mut counts.since_last);
                (since_last != 0).then(|| (key.clone(), since_last, counts.total))
            })
            .collect();
        (stats.total, rows)
    };
    for line in format_lines(seconds, crate::frame::current(), total, rows) {
        tracing::warn!("{line}");
    }
}

fn format_lines(seconds: u64, frame: u64, total: u64, mut rows: Vec<(Key, u64, u64)>) -> Vec<String> {
    rows.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut lines = vec![format!("DROPSTATS t={seconds} frame={frame} total={total}")];
    for ((reason, hash, digest), since_last, total) in rows.into_iter().take(20) {
        let mut line = format!("DROPSTATS  {reason:?} {hash}");
        if let Some(digest) = digest {
            line.push_str("/dxbc=");
            for byte in digest {
                let _ = write!(line, "{byte:02x}");
            }
        }
        let _ = write!(line, " {since_last} {total}");
        lines.push(line);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_drop_stats_in_interval_order_and_limits_rows() {
        let mut rows: Vec<_> = (0..21)
            .rev()
            .map(|i| ((Reason::NoFreeSlots, format!("{i:016x}").into(), None), 1, 100))
            .collect();
        rows.push((
            (Reason::NoHostPipelineWave64, "0123456789abcdef".into(), Some([0xab; 16])),
            2,
            3,
        ));

        let lines = format_lines(10, 42, 2103, rows);
        assert_eq!(lines.len(), 21);
        assert_eq!(lines[0], "DROPSTATS t=10 frame=42 total=2103");
        assert_eq!(
            lines[1],
            "DROPSTATS  NoHostPipelineWave64 0123456789abcdef/dxbc=abababababababababababababababab 2 3"
        );
        assert_eq!(lines[2], "DROPSTATS  NoFreeSlots 0000000000000000 1 100");
        assert_eq!(lines[20], "DROPSTATS  NoFreeSlots 0000000000000012 1 100");
    }
}
