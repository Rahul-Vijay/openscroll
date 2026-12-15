# OpenScroll

**An open-source, ad-free, bare-metal Rust news engine for India, Southeast Asia, and the global diaspora.**

Stop doomscrolling. OpenScroll replaces clickbait, wire spam, and black-box outrage feeds with **verified 55–60 word fact cards**, **multi-outlet framing contrast**, and a **transparent, livelihood-first ranking algorithm** that anyone can inspect and replay.

---

## Core Design Principles

1. **As Deterministic As Possible** — Clustering, wire deduplication, ownership collapse, objective scoring, rumor ceilings, Zoom-Stack ranking, and MMR diversity are all deterministic compiled Rust math. LLMs are strictly sandboxed to entity-masked rubric extraction and 60-word prose compression.
2. **Livelihood First, Zero Party Bias** — Enacted actions (`×1.0`) affecting real lives, safety, cost of living, and rights outrank political speeches and outrage cycles (`×0.15`) regardless of party.
3. **Personalize Topics, Never Viewpoints** — Each reader orders their own **Zoom Stack** (`Local City → State → Country → SEA → World`) and role/topic fit, while every user receives the exact same neutral verified facts and multi-outlet framing.
4. **Zero Public Voting (`∇_global = 0`)** — User relevance feedback stays strictly inside each user's private sandbox, making partisan upvote brigading mathematically impossible.
5. **Regional Media Parity** — Coverage breadth normalizes against each region's vetted outlet density so local Assam, Kerala, Odisha, or Sabah reporting competes fairly against Delhi, Mumbai, or Singapore.
6. **Bare-Metal Performance** — Structure-of-Arrays (SoA) hot planes, lock-free `ArcSwap` snapshots, precomputed L1-cached `u8` pairwise similarity matrices, and packed 128-byte user profiles (`10M users ≈ 1.28 GB`).

---

## Workspace Layout

```text
openscroll/
├── crates/
│   ├── openscroll-core/    # Shared SoA layouts, geo bitmasks, MinHash/LSH, scoring & MMR math
│   ├── openscroll-ingest/  # Binary 1: Stages 01–03 (Crawl → Dedup → Cluster → Score → Synthesize)
│   └── openscroll-serve/   # Binary 2: Stages 04–06 (Hot Snapshot → Zoom Stack → MMR → Rumor Radar)
└── registries/             # Public auditable registries (sources, ownership graph, neutral verbs)
```

---

## 6-Stage Pipeline

| Stage | Responsibility | Key Techniques |
| :--- | :--- | :--- |
| **01 · Ingest & Cluster** | Collapse syndicated wire copies & group multilingual events | `xxh3` 128-perm MinHash/LSH · BGE-M3 ONNX (`ort`) · NER overlap guard · Parent media collapse |
| **02 · Objective Scoring** | Ideology-blind importance scoring (`0..10`) | Entity-masked checklist · Action `×1.0` vs Talk `×0.15` · Cross-camp bridging · Regional density norm · Rumor cap (`≤4.5`) · Escape hatch (`≥6.5`) |
| **03 · Synthesis & Framing** | Verified 55–60w cards & multi-voice framing contrast | 2-pass Claim Matrix · 100% verbatim numeric lint · Loaded-verb neutralizer · Cosine divergence `D_frame` · 2-gate breaking buffer |
| **04 · Zoom Stack Ranking** | Per-user geographic & role ordering | Explicit shelves · `0.45 Obj + 0.35 Fit + 0.20 Fresh` · Clamped private LinUCB (`[0.30, 1.80]`) |
| **05 · Fairness Re-Ranker** | Topic diversity, safety override & weekly public drift ledger | L1-cached `u8` MMR (`λ=0.72`) · Controversy cap (`≤1 slot`) · Local emergency safety pin |
| **06 · Rumor Spike Audit** | WhatsApp forward verification & regional propaganda defense | Geo Z-score burst · Bot/astroturf entropy filter · Official/IFCN RAG · Streisand harm gate |

---

## Quick Start

```bash
# Run unit tests covering all algorithmic invariants (MinHash, density parity, rumor cap, escape hatch, MMR)
cargo test --workspace

# Build optimized native release binaries
cargo build --release --workspace

# Run binaries
./target/release/openscroll-ingest --help
./target/release/openscroll-serve --help
```

---

## Public Auditable Registries

* [`registries/sources.yaml`](registries/sources.yaml) — Vetted RSS, wire, regional, and official feeds across India, SEA, and global wires.
* [`registries/ownership_graph.json`](registries/ownership_graph.json) — Parent conglomerate mapping & regional vetted outlet density counts.
* [`registries/neutral_verbs.json`](registries/neutral_verbs.json) — Deterministic loaded-verb and clickbait replacement rules.

---

## License

Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE).
