# OpenScroll — Agent & Orchestration Operating Guide

This repository hosts **OpenScroll**: an open-source (AGPL-3.0), ad-free, bare-metal Rust news engine for India, Southeast Asia, and the global diaspora.

## 1. Orchestration & Subagent Workflow
- **Orchestrator role:** Coordinate architecture, break work into small disjoint slices, review every subagent diff strictly for correctness and bare-metal Rust performance (allocations, complexity, cache locality, clippy), and land clean atomic commits.
- **Default implementation subagents (`delegate_task`):**
  - `providerInstanceId`: `"opencode"`
  - `driverKind`: `"opencode"`
  - `model`: `"lithosai/deepseek-ai/DeepSeek-V4.1-Flash"`
  - `options`: `{ "variant": "high" }`
- **Parallel worktrees:** Run independent Rust tracks in parallel using `delegate_task` with `isolation: "worktree"` so subagents never collide on `Cargo.toml`, `Cargo.lock`, or Cargo build locks.
- **Review loop (2-attempt rule):** Do not immediately rewrite subagent work yourself. When review finds issues, guide the subagent with exact findings via a new `delegate_task` (never `t3_thread_send`). Only step in and edit directly if the subagent fails to resolve an issue after **2 attempts**.
- **No subagent git commits/pushes:** Subagents leave changes uncommitted in their worktree/workspace; the orchestrator reviews, verifies (`cargo test` + `cargo clippy`), and lands atomic commits onto `main`.

## 2. Git Hygiene (Strict Atomic Commits)
- **Small, single-purpose commits only** — even if it means hundreds or thousands of commits. Every commit must be independently compilable, pass tests, and be trivial to `git cherry-pick` or `git revert`.
- Never bundle unrelated refactors, clippy cleanups, and new features in the same commit.
- Remote `origin` is `https://github.com/Rahul-Vijay/openscroll.git` (push using `git -c credential.helper='!gh auth git-credential' push`).

## 3. Core Engineering Philosophy
- **As deterministic as possible:** Compiled Rust math owns clustering, wire deduplication, ownership collapse, scoring, rumor caps, Zoom-Stack ranking, MMR diversity, and numeric/verb verification. LLMs are strictly sandboxed to entity-masked rubric extraction and 55–60 word prose compression.
- **Bare-metal Rust standards:**
  - Rust Edition 2024, `mimalloc` global allocator, release LTO (`fat`), `codegen-units = 1`.
  - Structure-of-Arrays (SoA) hot planes, `O(1)` DFA lookups (`daachorse`), `Cow<str>` zero-alloc fast paths, packed 128-byte `UserProfileBin` (`const` size assertion), precomputed L1-cached `16 KB` `u8` pairwise similarity matrices per Zoom Block.
  - Every change must pass both:
    - `cargo test --workspace`
    - `cargo clippy --workspace --all-targets -- -D warnings` (zero warnings, zero overrides).

## 4. Non-Negotiable Algorithmic Invariants
1. **Personalize topics & geography, NEVER viewpoints:** Every user reads identical neutral verified facts and multi-outlet framing.
2. **Zero global voting (`∇_global = 0`):** User relevance feedback & source nudges stay isolated inside each user's private profile (essential beats clamped `[0.30, 1.80]`, source nudge clamped `±0.80`).
3. **Livelihood-first (`Action ×1.0` vs `Talk ×0.15`):** Enacted actions affecting safety, cost of living, rights, and jobs outrank political speeches and outrage regardless of party.
4. **Ownership & wire normalization:** Syndicated wire copies collapse via 128-perm b-bit MinHash (`τ_wire = 0.72`); sister outlets under one parent conglomerate count as 1 voice; regional coverage breadth normalizes by regional vetted outlet density (`k_reg = 0.35`).
5. **Truth & rumor guardrails:** `Evidence < 3.5` hard-caps `S_obj ≤ 4.5` with `UnverifiedClaim` badge + explicit `Evidence Gap`; documented local scoops (`L ≥ 7, E ≥ 7, ≤ 2 groups`) get escape-hatch floor `B_norm ≥ 6.5`; 100% verbatim numeric fidelity lint on 50–60w cards.

## 5. Current Status & Roadmap
See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full 6-stage specs, parameters, and Milestone 1–4 breakdown.

- **Completed on `main`:**
  - Workspace scaffold (`openscroll-core`, `openscroll-ingest`, `openscroll-serve`) + starter `registries/`
  - `openscroll-core::minhash` (256 B cache-aligned b-bit MinHash)
  - `openscroll-core::scoring` (Stage 02 objective scorer + bridging + regional parity + rumor cap + escape hatch)
  - `openscroll-core::ranking` (128 B `UserProfileBin` + SoA `BlockHotPlane` + L1 `u8` MMR — benchmarked at **9.55 µs/feed**, **104k feeds/sec** single-core)
  - `openscroll-core::lint` (`verify_numeric_fidelity`, `check_word_budget`, `O(1)` `daachorse` `Neutralizer`)
  - **Milestone 1 (Core Deterministic Pipeline & Serving):**
    - `openscroll-core::registry` & `contracts` (validated `sources.yaml` + `ownership_graph.json` loaders with sister-outlet collapse & `camp_correlation_rho`, plus `RawArticle` / `EventCluster` / `ScoredCluster` / `StoryCard`)
    - `openscroll-core::geo` & `masker` (`daachorse` India/SEA multilingual geo-alias normalizer + Stage 02 encounter-order blind entity masker `[PARTY_1]` / `[OUTLET_A]` + starter JSON registries)
    - `openscroll-ingest` (`feed` async conditional-GET RSS/Atom poller, `html` streaming `lol_html` + `bumpalo` extractor, `dedup` 32×4 banded LSH MinHash wire-dedup pipeline)
    - `openscroll-core::snapshot` & `openscroll-serve` (`rkyv` zero-copy `EditionSnapshot` + `LoadedEdition`, wait-free `ArcSwap` hot reload, `axum` `GET /v1/feed` with Glass-Box `"Why #1?"` traces)
  - **Milestone 2 (Multilingual Clustering):**
    - `openscroll-core::vector` & `ner` (`simsimd` L2/cosine/`i8`/1-bit vector math + `u8` pairwise similarity builder + deterministic Stage 01 NER entity extractor & `[0.80, 0.86)` merge guard excluding media outlets)
    - `openscroll-ingest::embed` (`TextEmbedder` trait + in-process `tokenizers` & `ort` `load-dynamic` INT8 BGE-M3 ONNX embedder + offline `HashProjectionEmbedder`)
    - `openscroll-ingest::cluster` (`usearch` `I8` / `B1` SIMD HNSW event clustering over `Δt ≤ 36h`, exact `simsimd` verification, sister-outlet collapse, and sliding-window eviction)
    - `openscroll-core::storyline` & `openscroll-ingest::pipeline` (multi-day `StorylineTracker` + material-update detector driving `Δt_material` gravity decay + end-to-end `Stage01Pipeline`)
- **Next up — Milestone 3 (Synthesis & Durable Storage):**
  - Stage 02/03 LLM client (`temp = 0`, entity-masked rubric checklist, 2-pass Claim Matrix, framing divergence `D_frame ≥ 0.28`, deterministic numeric/neutral-verb lint gate)
  - PostgreSQL 17 + `pgvector` (`sqlx`) durable archive + `heed` (LMDB) / `redb` 128-byte `UserProfileBin` store
  - Embedded `DuckDB` weekly public drift audit ledger
