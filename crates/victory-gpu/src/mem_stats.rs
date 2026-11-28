//! Opt-in memory counters sampled from the host's periodic sweep.

#[cfg(windows)]
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};

#[cfg(windows)]
fn interval_ms() -> Option<u64> {
    static INTERVAL: OnceLock<Option<u64>> = OnceLock::new();
    *INTERVAL.get_or_init(|| {
        let seconds: u64 = std::env::var("VICTORY_MEM_STATS").ok()?.trim().parse().ok()?;
        match seconds {
            0 => None,
            1 => Some(10_000),
            seconds => seconds.checked_mul(1000),
        }
    })
}

#[cfg(windows)]
pub(crate) fn enabled() -> bool {
    interval_ms().is_some()
}

#[cfg(windows)]
pub(crate) fn log_if_due(host: &crate::host::Host, video_memory: Option<[u64; 4]>) {
    use crate::{descriptor, frame, pool, resource, shadow, texture};

    let Some(interval) = interval_ms() else { return };
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now.saturating_sub(last) < interval
        || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err()
    {
        return;
    }

    let fills = resource::KINDS[0].load(Relaxed);
    let non_fills = resource::HOST_TEXTURES[0].load(Relaxed).saturating_sub(fills);
    let stats = MemoryStats {
        t_sec: now / 1000,
        frame: frame::current(),
        placed_textures: resource::placed_textures(),
        textures_set_len: resource::textures_set_len(),
        fills,
        non_fills,
        depth_twins: resource::TWINS[0].load(Relaxed),
        through_buffers: texture::through_count(),
        pool: pool::texture_counts(),
        retired: crate::host::retired_memory(host),
        replaced_len: resource::replaced_len(),
        kept_slots: descriptor::host::kept_slots(),
        snapshots: shadow::snapshot_pool_counts(),
        exact: shadow::exact_counts(),
        card_staging_bytes: shadow::card_staging_bytes(),
        video_memory,
        process_memory: process_memory(),
    };
    // The release launcher defaults to a warning filter. The switch is the opt-in for this line.
    tracing::warn!("{}", format_line(&stats));
}

#[cfg(windows)]
fn process_memory() -> Option<[u64; 3]> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut counters = PROCESS_MEMORY_COUNTERS_EX {
        cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        ..Default::default()
    };
    // SAFETY: the EX structure starts with PROCESS_MEMORY_COUNTERS and cb gives its full size.
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&raw mut counters).cast::<PROCESS_MEMORY_COUNTERS>(),
            counters.cb,
        )
    };
    (ok != 0).then_some([
        counters.PrivateUsage as u64,
        counters.WorkingSetSize as u64,
        counters.PagefileUsage as u64,
    ])
}

struct MemoryStats {
    t_sec: u64,
    frame: u64,
    placed_textures: u64,
    textures_set_len: usize,
    fills: u64,
    non_fills: u64,
    depth_twins: u64,
    through_buffers: usize,
    pool: [u64; 6],
    retired: (usize, u64),
    replaced_len: usize,
    kept_slots: u64,
    snapshots: (u64, u64),
    exact: (u64, u64),
    card_staging_bytes: u64,
    video_memory: Option<[u64; 4]>,
    process_memory: Option<[u64; 3]>,
}

fn format_line(stats: &MemoryStats) -> String {
    let [blocks, empty, partial, pool_bytes, held_bytes, free_bytes] = stats.pool;
    let (retired, retired_bytes) = stats.retired;
    let (snapshots, snapshot_bytes) = stats.snapshots;
    let (exact, exact_bytes) = stats.exact;
    let [local_budget, local_usage, non_local_budget, non_local_usage] =
        stats.video_memory.map_or_else(|| std::array::from_fn(|_| "NA".to_owned()), |v| v.map(|n| n.to_string()));
    let [private, working_set, pagefile] =
        stats.process_memory.map_or_else(|| std::array::from_fn(|_| "NA".to_owned()), |v| v.map(|n| n.to_string()));
    format!(
        "MEMSTATS t_sec={} frame={} placed_textures={} textures_set_len={} \
         host_copies_fills={} host_copies_non_fills={} depth_twins={} through_buffers={} \
         texture_pool_blocks={blocks} texture_pool_free_full_blocks={empty} texture_pool_partial_blocks={partial} \
         texture_pool_bytes={pool_bytes} texture_pool_held_bytes={held_bytes} texture_pool_free_bytes={free_bytes} \
         retired_len={retired} retired_bytes={retired_bytes} replaced_len={} host_heap_kept_slots={} \
         snapshot_pool_count={snapshots} snapshot_pool_bytes={snapshot_bytes} exact_count={exact} exact_bytes={exact_bytes} \
         card_staging_bytes={} dxgi_local_budget_bytes={local_budget} dxgi_local_usage_bytes={local_usage} \
         dxgi_non_local_budget_bytes={non_local_budget} dxgi_non_local_usage_bytes={non_local_usage} \
         process_private_bytes={private} process_working_set_bytes={working_set} process_pagefile_bytes={pagefile}",
        stats.t_sec, stats.frame, stats.placed_textures, stats.textures_set_len,
        stats.fills, stats.non_fills, stats.depth_twins, stats.through_buffers,
        stats.replaced_len, stats.kept_slots, stats.card_staging_bytes,
    )
}

#[cfg(test)]
mod tests {
    use super::{MemoryStats, format_line};

    #[test]
    fn formats_one_memstats_line() {
        let mut stats = MemoryStats {
            t_sec: 10,
            frame: 600,
            placed_textures: 1,
            textures_set_len: 2,
            fills: 3,
            non_fills: 4,
            depth_twins: 5,
            through_buffers: 6,
            pool: [7, 8, 9, 10, 11, 12],
            retired: (13, 14),
            replaced_len: 15,
            kept_slots: 16,
            snapshots: (17, 18),
            exact: (19, 20),
            card_staging_bytes: 21,
            video_memory: Some([22, 23, 24, 25]),
            process_memory: Some([26, 27, 28]),
        };
        assert_eq!(
            format_line(&stats),
            "MEMSTATS t_sec=10 frame=600 placed_textures=1 textures_set_len=2 \
             host_copies_fills=3 host_copies_non_fills=4 depth_twins=5 through_buffers=6 \
             texture_pool_blocks=7 texture_pool_free_full_blocks=8 texture_pool_partial_blocks=9 \
             texture_pool_bytes=10 texture_pool_held_bytes=11 texture_pool_free_bytes=12 \
             retired_len=13 retired_bytes=14 replaced_len=15 host_heap_kept_slots=16 \
             snapshot_pool_count=17 snapshot_pool_bytes=18 exact_count=19 exact_bytes=20 \
             card_staging_bytes=21 dxgi_local_budget_bytes=22 dxgi_local_usage_bytes=23 \
             dxgi_non_local_budget_bytes=24 dxgi_non_local_usage_bytes=25 \
             process_private_bytes=26 process_working_set_bytes=27 process_pagefile_bytes=28"
        );
        stats.video_memory = None;
        stats.process_memory = None;
        assert!(format_line(&stats).ends_with(
            "dxgi_local_budget_bytes=NA dxgi_local_usage_bytes=NA dxgi_non_local_budget_bytes=NA \
             dxgi_non_local_usage_bytes=NA process_private_bytes=NA process_working_set_bytes=NA process_pagefile_bytes=NA"
        ));
    }
}
