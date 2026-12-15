# OpenScroll Core Technical Architecture

This document summarizes the 6-stage bare-metal Rust architecture, data contracts, parameters, and milestones for **OpenScroll**.

## Core Stack (Zero Bloat)
- **2 Rust binaries (`openscroll-ingest`, `openscroll-serve`) + 1 shared library (`openscroll-core`)**
- **Runtime & memory:** Rust 2024, `lto = "fat"`, `codegen-units = 1`, `mimalloc`, `tokio` (swappable to `monoio`/`io_uring`), `bumpalo` scratch arenas
- **Text & vectors:** `lol_html`, `feed-rs`, `xxhash-rust`, `daachorse`, `tokenizers` + `ort` (INT8 BGE-M3 ONNX in-process, zero Python), `usearch` (1-bit binary + `i8` SIMD HNSW), `simsimd`
- **Handoff & serving:** `rkyv` + `memmap2` + `arc-swap` + `axum` + `zstd` (custom dictionary) + vectored `writev`
- **Storage:** `heed` (LMDB) / `redb` for 128-byte `UserProfileBin` (`10M users = 1.28 GB`) · PostgreSQL 17 + `pgvector` (`sqlx`) for durable archive · embedded `DuckDB` for weekly public drift audits

## 6-Stage Pipeline & Key Parameters

### Stage 01 — Ingestion, Wire Dedup & Multilingual Clustering
- **Input:** `RawArticle { article_id, source_id, lang, published_at, title, body_text, citations[] }`
- **Output:** `EventCluster { cluster_id, articles[], wire_collapsed, parent_groups[], outlet_types[], geo_scope, entities, centroid_vec }`
- **Algorithms:** 5-word shingle 128-perm b-bit MinHash/LSH (`τ_wire = 0.72`), INT8 BGE-M3 multilingual embeddings (`Δt ≤ 36h`, merge if `cos ≥ 0.86` or `cos ≥ 0.80 ∧ |E_a ∩ E_c| ≥ 1`), parent media-group ownership collapse.

### Stage 02 — Ideology-Blind Objective Scoring
- **Input:** `EventCluster` + `ownership_graph.json` + masked text
- **Output:** `ScoredCluster { s_obj, livelihood, evidence, breadth_norm, freshness, verification_tier, flags }`
- **Formulas:**
  - `L = (0.55·Domain + 0.45·PopScale) × α_action` (`Enacted = 1.0`, `Proposal = 0.60`, `Talk = 0.15`)
  - `B_eff = Σ_g (1 - 0.60·ρ_camp(g)) · type_bonus(g)`
  - `B_norm = 10 · min(1, ln(1 + B_eff) / ln(1 + max(3, 0.35·N_region)))`
  - `S_obj = 0.40·L + 0.30·E + 0.30·B_norm`
  - **Guards:** Rumor cap `E < 3.5 → S_obj ≤ 4.5`; Escape hatch `L ≥ 7 ∧ E ≥ 7 ∧ |G| ≤ 2 → B_norm ≥ 6.5`; Material-update gravity decay `Fresh(t) = 1 / (1 + Δt_material / H_cat)^G_cat`.

### Stage 03 — Grounded 60-Word Synthesis & Framing Divergence
- **Input:** `ScoredCluster` + source texts
- **Output:** `StoryCard { headline_neutral, summary_60w, word_count, badge, evidence_gap, d_frame, framing_perspectives[], claim_tracker_status }`
- **Algorithms:** 2-gate breaking buffer (`3–10m` hold unless `|G| ≥ 2` or primary doc), 2-pass Claim Matrix (Corroborated Facts vs Unverified Claims vs Official Counter-Records vs Evidence Gap), `daachorse` neutral-verb lint, 100% verbatim numeric fidelity check, cosine divergence `D_frame ≥ 0.28` triggering `"How Outlets Frame This"` (zero Left/Right labels).

### Stage 04 — Personal Zoom Stack & Bounded Private Ranking
- **Input:** `StoryCard[]` + `UserProfileBin` (128 bytes)
- **Output:** `RankedBlock[]` per explicit geographic/beat shelf
- **Formulas:** `Score(u, c) = 0.45·S_obj + 0.35·S_fit + 0.20·(10·Fresh)`. Clamped private topic multipliers `m_u ∈ [0.30, 1.80]` for essential beats (`0.0` allowed for Sports/Cinema), source nudge `δ_src ∈ [-0.80, +0.80]`, strictly `∇_global = 0`.

### Stage 05 — Post-Ranking Fairness Re-Ranker & Weekly Drift Audits
- **Input:** `RankedBlock[]` + per-block `16 KB` `u8` pairwise similarity matrix
- **Output:** `FinalFeed` + `"Why #1?"` traces + public weekly drift ledger
- **Algorithms:** Emergency pin (`L ≥ 9 ∧ E ≥ 8 ∧ geo_match`), MMR (`λ = 0.72`), controversy cap (`≤ 1 slot`), general beat ceiling (`≤ 35%`).

### Stage 06 — WhatsApp Rumor-Spike & 3-Gate Anti-Propaganda Audit
- **Gate 1 (Astroturf filter):** Geo Z-score (`Z_geo ≥ 3.5`, `N_org ≥ 50` over 2h ring buffers + HyperLogLog++) + bot burst entropy (`P_bot ≥ 0.70` quarantined).
- **Gate 2 (Truth RAG):** Live `StoryCard` index + official circulars (RBI/NPCI/PIB/IMD/EC) + IFCN fact-checkers + reverse-hoax vector match (`τ_hoax = 0.88`).
- **Gate 3 (Streisand gate):** `Harm < 6.0` → private 50w reply only; `Harm ≥ 6.0` + clear evidence → truth-first Local Debunk Card; `Harm ≥ 7.5` + ambiguous → blind 3/5 cross-group reviewer panel.

## Milestones
- **Milestone 1 (Core Deterministic Pipeline & Serving):** Registry loaders, `daachorse` geo/entity masker, async RSS + `lol_html` crawler, `rkyv` snapshot handoff, `axum` `GET /v1/feed`.
- **Milestone 2 (Multilingual Clustering):** In-process `tokenizers` + `ort` INT8 BGE-M3 + `usearch` HNSW + NER overlap merge guard + storyline timeline linking.
- **Milestone 3 (Synthesis & Durable Storage):** Stage 02/03 LLM client (`temp = 0`, entity-masked checklist, 2-pass Claim Matrix, framing divergence) + Postgres/`pgvector` + LMDB user profiles + DuckDB weekly drift audit.
- **Milestone 4 (Rumor Radar):** Stage 06 lock-free geo Z-score ring buffers, HyperLogLog++, bot-burst filter, and reverse-hoax lookup.
