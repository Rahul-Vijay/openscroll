//! OpenScroll Serve Binary (Stages 04–06):
//! Lock-free SoA hot plane + 128-byte UserProfileBin + L1-cached u8 MMR re-ranker.

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use mimalloc::MiMalloc;
use openscroll_core::ranking::{
    BlockHotPlane, MAX_BLOCK_STORIES, MAX_TOPICS, UserProfileBin, rank_and_diversify,
};
use openscroll_core::snapshot::LoadedEdition;
use openscroll_serve::demo::build_demo_edition;
use openscroll_serve::profile_store::{LmdbProfileConfig, LmdbProfileStore};
use openscroll_serve::server::{AppState, build_router};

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

fn print_help() {
    println!("openscroll-serve {}", env!("CARGO_PKG_VERSION"));
    println!("Stages 04–06 bare-metal edge feed server\n");
    println!("USAGE:");
    println!("  openscroll-serve [--bench]");
    println!(
        "  openscroll-serve serve [--bind 127.0.0.1:8080] [--snapshot /path/to/edition.rkyv] [--profile-db /path/to/profiles]"
    );
}

fn parse_serve_args(args: &[String]) -> Result<(String, Option<PathBuf>, Option<PathBuf>), String> {
    let mut bind = "127.0.0.1:8080".to_string();
    let mut snapshot: Option<PathBuf> = None;
    let mut profile_db: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--bind" {
            i += 1;
            let value = args
                .get(i)
                .ok_or_else(|| "--bind requires an address value".to_string())?;
            bind = value.clone();
        } else if let Some(value) = arg.strip_prefix("--bind=") {
            bind = value.to_string();
        } else if arg == "--snapshot" {
            i += 1;
            let value = args
                .get(i)
                .ok_or_else(|| "--snapshot requires a path value".to_string())?;
            snapshot = Some(PathBuf::from(value));
        } else if let Some(value) = arg.strip_prefix("--snapshot=") {
            snapshot = Some(PathBuf::from(value));
        } else if arg == "--profile-db" {
            i += 1;
            let value = args
                .get(i)
                .ok_or_else(|| "--profile-db requires a directory value".to_string())?;
            profile_db = Some(PathBuf::from(value));
        } else if let Some(value) = arg.strip_prefix("--profile-db=") {
            profile_db = Some(PathBuf::from(value));
        } else {
            return Err(format!("unknown serve argument: {arg}"));
        }
        i += 1;
    }
    Ok((bind, snapshot, profile_db))
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

fn run_serve(args: &[String]) -> Result<(), String> {
    let (bind, snapshot_path, profile_db) = parse_serve_args(args)?;
    let edition = match snapshot_path.as_deref() {
        Some(path) => LoadedEdition::from_file(path)
            .map_err(|err| format!("failed to load snapshot {}: {err}", path.display()))?,
        None => {
            let snapshot = build_demo_edition();
            LoadedEdition::from_snapshot(&snapshot)
                .map_err(|err| format!("failed to build demo edition: {err}"))?
        }
    };
    let state = match profile_db {
        Some(dir) => {
            let store = LmdbProfileStore::open(&dir, LmdbProfileConfig::default())
                .map_err(|err| format!("failed to open profile db {}: {err}", dir.display()))?;
            AppState::with_profile_store(edition, snapshot_path, Arc::new(store))
        }
        None => AppState::new(edition, snapshot_path),
    };
    let app = build_router(state);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .map_err(|err| format!("failed to start tokio runtime: {err}"))?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&bind)
            .await
            .map_err(|err| format!("failed to bind {bind}: {err}"))?;
        println!("openscroll-serve listening on http://{bind}");
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
            .map_err(|err| format!("server error: {err}"))
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        return;
    }
    if args.first().is_some_and(|a| a == "serve") {
        if let Err(err) = run_serve(&args[1..]) {
            eprintln!("openscroll-serve: {err}");
            std::process::exit(1);
        }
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
