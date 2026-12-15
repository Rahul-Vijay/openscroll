//! OpenScroll Serve Binary (Stages 04–06):
//! Lock-free SoA hot plane + 128-byte UserProfileBin + L1-cached u8 MMR re-ranker.

use std::hint::black_box;
use std::time::Instant;

use mimalloc::MiMalloc;
use openscroll_core::ranking::{
    BlockHotPlane, MAX_BLOCK_STORIES, MAX_TOPICS, UserProfileBin, rank_and_diversify,
};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn build_synthetic_block() -> BlockHotPlane {
    let mut plane = BlockHotPlane {
        len: MAX_BLOCK_STORIES,
        ..BlockHotPlane::default()
    };
    for i in 0..MAX_BLOCK_STORIES {
        plane.story_ids[i] = 10_000 + i as u64;
        plane.s_obj[i] = 4.5 + ((i * 37) % 55) as f32 * 0.1;
        plane.freshness[i] = 0.55 + ((i * 13) % 45) as f32 * 0.01;
        plane.geo_mask[i] = 1u64 << (i % 8);
        plane.topic_id[i] = (i % MAX_TOPICS) as u8;
        plane.controversy_id[i] = if i % 11 == 0 { (i / 11 + 1) as u16 } else { 0 };
        plane.emergency_flag[i] = u8::from(i == 0);
        for j in 0..MAX_BLOCK_STORIES {
            let sim = if i == j {
                255
            } else if plane.topic_id[i] == (j % MAX_TOPICS) as u8 {
                120
            } else {
                24
            };
            plane.sim_u8[i * MAX_BLOCK_STORIES + j] = sim;
        }
    }
    plane
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("openscroll-serve {}", env!("CARGO_PKG_VERSION"));
        println!("Stages 04–06 bare-metal edge feed server\n");
        println!("USAGE:\n  openscroll-serve [--bench]");
        return;
    }

    let plane = build_synthetic_block();
    let mut user = UserProfileBin::default();
    user.apply_private_feedback(1, 50, true);
    let role_fit = [7.5f32; MAX_TOPICS];
    let mut out = Vec::with_capacity(16);

    let iters: usize = 200_000;
    let start = Instant::now();
    for _ in 0..iters {
        rank_and_diversify(
            black_box(&plane),
            black_box(&user),
            0b0001,
            black_box(&role_fit),
            0.72,
            15,
            &mut out,
        );
        black_box(&out);
    }
    let elapsed = start.elapsed();
    let ns_per_feed = elapsed.as_nanos() as f64 / iters as f64;
    let feeds_per_sec = 1e9 / ns_per_feed;

    println!(
        "openscroll-serve bench (128 candidates → top 15 MMR, single core): {:.2} µs/feed | {:.0} feeds/sec | UserProfileBin={} B",
        ns_per_feed / 1_000.0,
        feeds_per_sec,
        core::mem::size_of::<UserProfileBin>()
    );
}
