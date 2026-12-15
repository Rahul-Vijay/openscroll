//! OpenScroll Ingest Binary (Stages 01–05):
//! RSS/HTML crawl → MinHash wire dedup → Multilingual clustering → Objective scoring →
//! Grounded 60w synthesis → Archive/Audit/Snapshot edition compiler.

use std::future::Future;
use std::pin::Pin;

use mimalloc::MiMalloc;
use openscroll_core::contracts::RawArticle;
use openscroll_core::geo::GeoNormalizer;
use openscroll_core::lint::{Neutralizer, verify_numeric_fidelity};
use openscroll_core::masker::EntityMasker;
use openscroll_core::minhash::{DEFAULT_SHINGLE_WORDS, DEFAULT_WIRE_JACCARD_MIN, MinHashSig};
use openscroll_core::registry::{OwnershipGraph, SourceRegistry};
use openscroll_core::scoring::{
    ActionClass, ClusterScoreInput, OutletType, ScoringParams, score_cluster,
};
use openscroll_core::snapshot::LoadedEdition;
use openscroll_core::storyline::{Storyline, StorylineConfig};
use openscroll_ingest::archive::{ArchiveStore, InMemoryArchive};
use openscroll_ingest::audit::{AuditDriftThresholds, DriftAuditLedger};
use openscroll_ingest::cluster::ClusterConfig;
use openscroll_ingest::dedup::{DedupDecision, WireDedupIndex, WireDoc};
use openscroll_ingest::edition::{
    EditionCompileConfig, EditionCompileContext, build_default_zoom_blocks, compile_edition,
};
use openscroll_ingest::embed::HashProjectionEmbedder;
use openscroll_ingest::html::HtmlExtractor;
use openscroll_ingest::llm::{LlmClient, LlmError, LlmRequest, LlmResponse};
use openscroll_ingest::pipeline::{Stage01ArticleOutcome, Stage01Pipeline};
use openscroll_ingest::runner::{RunnerConfig, run_daemon};
use openscroll_ingest::synthesize::{BreakingGateConfig, SynthesisConfig};

const SOURCES_YAML: &str = include_str!("../../../registries/sources.yaml");
const OWNERSHIP_JSON: &str = include_str!("../../../registries/ownership_graph.json");
const GEO_JSON: &str = include_str!("../../../registries/geo_aliases.json");
const MASK_JSON: &str = include_str!("../../../registries/entity_mask_dict.json");
const NEUTRAL_JSON: &str = include_str!("../../../registries/neutral_verbs.json");

struct SmokeLlm;

impl LlmClient for SmokeLlm {
    fn complete<'a>(
        &'a self,
        request: &'a LlmRequest,
    ) -> Pin<Box<dyn Future<Output = Result<LlmResponse, LlmError>> + Send + 'a>> {
        let system = request
            .messages
            .first()
            .map(|message| message.content.as_str())
            .unwrap_or("");
        let content = if system.contains("rubric extractor") {
            r#"{"domain_score":9.0,"population_scale":8.5,"action_class":"Enacted","evidence_score":8.8,"gravity_half_life_hours":8.0,"gravity_exponent":1.5}"#.to_string()
        } else if system.contains("claim-matrix") {
            r#"{"corroborated_facts":["The RBI cut the repo rate by 25 bps to 6.00 percent."],"unverified_claims":[],"official_counter_records":[],"evidence_gap":null,"claim_tracker_status":"Corroborated","outlet_framings":[]}"#.to_string()
        } else {
            r#"{"headline_neutral":"RBI cuts repo rate by 25 bps","summary_60w":"The Reserve Bank of India cut the repo rate by 25 basis points to 6.00 percent on Monday, a decision that lowers home loan interest costs for borrowers across the country while banks adjust deposit rates and lending terms for customers nationwide today, and financial planners review household budgets and savings plans carefully after the announcement."}"#.to_string()
        };
        Box::pin(async move {
            Ok(LlmResponse {
                content,
                model: "offline-smoke".to_string(),
                usage: None,
            })
        })
    }
}

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("openscroll-ingest {}", env!("CARGO_PKG_VERSION"));
        println!(
            "Stages 01–05 batch worker (Crawl → Dedup → Cluster → Score → Synthesize → Edition)\n"
        );
        println!("USAGE:\n  openscroll-ingest [--smoke-test]");
        println!("  openscroll-ingest run [OPTIONS]\n");
        println!("OPTIONS:");
        println!("  --smoke-test, --help, -h");
        println!("\nRUN OPTIONS:");
        println!("  --registries-dir <DIR>        Registry directory (default: registries)");
        println!(
            "  --snapshot-out <PATH>         Atomic rkyv snapshot output (default: data/edition.rkyv)"
        );
        println!(
            "  --audit-db <PATH>             DuckDB drift audit ledger (default: data/audit.duckdb)"
        );
        println!(
            "  --llm-base-url <URL>          OpenAI-compatible endpoint (env OPENSCROLL_LLM_BASE_URL / OPENAI_BASE_URL)"
        );
        println!(
            "  --llm-model <MODEL>           Model name (env OPENSCROLL_LLM_MODEL)"
        );
        println!(
            "  --llm-api-key <KEY>           API key (env OPENSCROLL_LLM_API_KEY / OPENAI_API_KEY; optional locally)"
        );
        println!("  --onnx-model <PATH>           Optional BGE-M3 INT8 ONNX model");
        println!("  --onnx-tokenizer <PATH>       Optional BGE-M3 tokenizer.json (required with --onnx-model)");
        println!("  --onnx-dylib <PATH>           Optional ONNX Runtime shared library path");
        println!(
            "  --reload-url <URL>            Optional POST /v1/admin/reload hook to openscroll-serve"
        );
        println!(
            "  --interval-secs <N>           Daemon loop interval seconds (0 = run once)"
        );
        println!(
            "  --max-articles-per-feed <N>   Max feed entries ingested per source (default: 10)"
        );
        println!("  --edition-id-prefix <PREFIX>  Edition id prefix (default: ed)");
        println!("  --once                        Run one cycle and exit");
        println!("\nPIPELINE MODULES:");
        println!(
            "  feed       Async RSS 2.0 / Atom / RSS 1.0 poller with conditional GET and retries"
        );
        println!(
            "  html       Streaming lol_html main-body & citation extractor with bumpalo arena"
        );
        println!("  dedup      32-band × 4-row MinHash LSH wire-copy deduplication pipeline");
        println!(
            "  embed      In-process ONNX BGE-M3 (ort + tokenizers) and offline hash embedders"
        );
        println!(
            "  cluster    usearch I8/B1 HNSW event clustering with Δt ≤ 36h and NER merge guard"
        );
        println!(
            "  pipeline   End-to-end Stage 01 dedup → NER/geo → embed → HNSW → storyline worker"
        );
        println!(
            "  llm        Sandboxed OpenAI-compatible HTTP LLM client (temperature = 0, JSON mode)"
        );
        println!(
            "  synthesize Stage 02/03 blind rubric scoring, breaking buffer, grounded 60w synthesis"
        );
        println!(
            "  archive    PostgreSQL 17 + pgvector durable archive (sqlx) and in-memory store"
        );
        println!("  audit      Embedded DuckDB weekly drift audit ledger with Parquet export");
        println!(
            "  edition    End-to-end Stages 01–05 edition compiler and atomic rkyv snapshot writer"
        );
        println!(
            "  runner     Production batch/daemon worker CLI (`run`) with reload hook"
        );
        return;
    }

    if args.get(1).map(String::as_str) == Some("run") {
        let config = match RunnerConfig::from_cli_args(&args[2..]) {
            Ok(config) => config,
            Err(err) => {
                eprintln!("openscroll-ingest run: {err}");
                std::process::exit(2);
            }
        };
        let runtime = match tokio::runtime::Runtime::new() {
            Ok(runtime) => runtime,
            Err(err) => {
                eprintln!("openscroll-ingest run: failed to start async runtime: {err}");
                std::process::exit(1);
            }
        };
        if let Err(err) = runtime.block_on(run_daemon(&config)) {
            eprintln!("openscroll-ingest run failed: {err}");
            std::process::exit(1);
        }
        return;
    }

    // Default smoke-test validating Stage 01 wire dedup + HTML extraction + Stage 02 Scorer + Stage 03 Numeric Lint
    let wire_a = "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00% on Monday morning, reducing floating home loan EMIs and prompting commercial banks to revise fixed deposit yields across all maturities nationwide. Governor officials noted that retail inflation stayed within the 4% target band and projected steady GDP growth through the next fiscal year.";
    let wire_b = "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00% today, reducing floating home loan EMIs and prompting commercial banks to revise fixed deposit yields across all maturities nationwide. Governor officials noted that retail inflation stayed within the 4% target band and projected steady GDP growth through the next fiscal year.";
    let sig_a = MinHashSig::from_text(wire_a, DEFAULT_SHINGLE_WORDS);
    let sig_b = MinHashSig::from_text(wire_b, DEFAULT_SHINGLE_WORDS);

    let mut dedup = WireDedupIndex::default();
    let first = dedup.insert(WireDoc::from_text(1, "pti", "pti-group", 100, wire_a));
    let second = dedup.insert(WireDoc::from_text(2, "ani", "ani-group", 200, wire_b));
    let dedup_ok = matches!(first, DedupDecision::NewCanonical { .. })
        && matches!(second, DedupDecision::CollapsedWireCopy { .. });

    let mut extractor = HtmlExtractor::new();
    let extracted = extractor.extract(
        br#"<html><head><title>RBI cuts repo rate</title></head><body><nav>Menu Home</nav><article><h1>RBI cuts repo rate</h1><p>Home loan EMIs fall by 25 bps to 6.00% across banks.</p><p>Read the <a href="https://rbi.org.in/pressrelease">official release</a>.</p></article></body></html>"#,
    );
    let html_ok = extracted
        .as_ref()
        .map(|page| {
            page.body_text.contains("Home loan EMIs fall")
                && !page.body_text.contains("Menu Home")
                && page.citations.len() == 1
        })
        .unwrap_or(false);

    let scored = score_cluster(
        &ClusterScoreInput {
            domain_score: 9.5,
            population_scale: 9.3,
            action_class: ActionClass::Enacted,
            evidence_score: 9.8,
            parent_group_types: vec![
                OutletType::OfficialPrimary,
                OutletType::Business,
                OutletType::NationalDaily,
                OutletType::RegionalLocal,
            ],
            camp_correlation_rho: 0.08,
            region_vetted_count: 24,
            hours_since_material_update: 1.0,
            gravity_half_life_hours: 8.0,
            gravity_exponent: 1.4,
        },
        &ScoringParams::default(),
    );

    let summary =
        "RBI cut the repo rate by 25 bps to 6.00%, revising home loan EMIs and bank FD yields.";
    let lint_ok = verify_numeric_fidelity(summary, &[wire_a]).is_ok();

    let stage01_ok = (|| -> Option<bool> {
        let sources = SourceRegistry::from_yaml_str(SOURCES_YAML).ok()?;
        let ownership = OwnershipGraph::from_json_str(OWNERSHIP_JSON).ok()?;
        let geo = GeoNormalizer::from_json_str(GEO_JSON).ok()?;
        let masker = EntityMasker::from_json_str(MASK_JSON).ok()?;
        let mut pipeline = Stage01Pipeline::new(
            sources,
            ownership,
            geo,
            masker,
            HashProjectionEmbedder::new(256),
            ClusterConfig {
                dims: 256,
                ..ClusterConfig::default()
            },
            StorylineConfig::default(),
        )
        .ok()?;
        let a = RawArticle {
            article_id: RawArticle::compute_id("rbi_press", "https://rbi.org.in/smoke-1"),
            source_id: "rbi_press".to_string(),
            url: "https://rbi.org.in/smoke-1".to_string(),
            lang: "en".to_string(),
            published_at: 1_766_000_000,
            title: "RBI cuts repo rate by 25 bps to 6.00%".to_string(),
            body_text: wire_a.to_string(),
            citations: Vec::new(),
        };
        let b = RawArticle {
            article_id: RawArticle::compute_id(
                "indian_express_india",
                "https://ie.example/smoke-2",
            ),
            source_id: "indian_express_india".to_string(),
            url: "https://ie.example/smoke-2".to_string(),
            lang: "en".to_string(),
            published_at: 1_766_000_300,
            title: "RBI cuts repo rate by 25 bps to 6.00%".to_string(),
            body_text: wire_b.to_string(),
            citations: Vec::new(),
        };
        let first_ok = matches!(
            pipeline.ingest_article(a).ok()?,
            Stage01ArticleOutcome::Clustered { .. }
        );
        let second_ok = matches!(
            pipeline.ingest_article(b).ok()?,
            Stage01ArticleOutcome::CollapsedWireCopy { .. }
        );
        let decisions = pipeline.sync_storylines().ok()?;
        Some(first_ok && second_ok && decisions.len() == 1 && pipeline.storylines().len() == 1)
    })()
    .unwrap_or(false);

    let m3_edition_ok = (|| -> Option<bool> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok()?;
        runtime.block_on(async {
            let sources = SourceRegistry::from_yaml_str(SOURCES_YAML).ok()?;
            let ownership = OwnershipGraph::from_json_str(OWNERSHIP_JSON).ok()?;
            let geo = GeoNormalizer::from_json_str(GEO_JSON).ok()?;
            let pipeline_masker = EntityMasker::from_json_str(MASK_JSON).ok()?;
            let neutralizer = Neutralizer::from_json_str(NEUTRAL_JSON).ok()?;
            let mut pipeline = Stage01Pipeline::new(
                sources,
                ownership,
                geo,
                pipeline_masker,
                HashProjectionEmbedder::new(256),
                ClusterConfig {
                    dims: 256,
                    ..ClusterConfig::default()
                },
                StorylineConfig::default(),
            )
            .ok()?;
            let a = RawArticle {
                article_id: RawArticle::compute_id("rbi_press", "https://rbi.org.in/smoke-1"),
                source_id: "rbi_press".to_string(),
                url: "https://rbi.org.in/smoke-1".to_string(),
                lang: "en".to_string(),
                published_at: 1_766_000_000,
                title: "RBI cuts repo rate by 25 bps to 6.00%".to_string(),
                body_text: wire_a.to_string(),
                citations: Vec::new(),
            };
            let b = RawArticle {
                article_id: RawArticle::compute_id(
                    "indian_express_india",
                    "https://ie.example/smoke-2",
                ),
                source_id: "indian_express_india".to_string(),
                url: "https://ie.example/smoke-2".to_string(),
                lang: "en".to_string(),
                published_at: 1_766_000_300,
                title: "RBI cuts repo rate by 25 bps to 6.00%".to_string(),
                body_text: wire_b.to_string(),
                citations: Vec::new(),
            };
            pipeline.ingest_article(a).ok()?;
            pipeline.ingest_article(b).ok()?;
            pipeline.sync_storylines().ok()?;
            let clusters = pipeline.export_clusters().ok()?;
            let storylines: Vec<Storyline> = pipeline.storylines().into_iter().cloned().collect();

            let archive = InMemoryArchive::new();
            let mut ledger = DriftAuditLedger::open_in_memory().ok()?;
            let masker = EntityMasker::from_json_str(MASK_JSON).ok()?;
            let llm = SmokeLlm;
            let embedder = HashProjectionEmbedder::new(256);
            let blocks = build_default_zoom_blocks(pipeline.geo());
            let config = EditionCompileConfig {
                edition_id: 1,
                now_unix: 1_766_000_400,
                blocks,
                breaking_gate: BreakingGateConfig::default(),
                scoring_params: ScoringParams::default(),
                synthesis_config: SynthesisConfig::default(),
            };
            let output = {
                let mut context = EditionCompileContext {
                    sources: pipeline.sources(),
                    ownership: pipeline.ownership(),
                    masker: &masker,
                    neutralizer: &neutralizer,
                    llm: &llm,
                    embedder: &embedder,
                    archive: &archive,
                    audit_ledger: &mut ledger,
                    config: &config,
                };
                compile_edition(&clusters, &storylines, &mut context)
                    .await
                    .ok()?
            };
            let snapshot_valid = LoadedEdition::from_snapshot(&output.snapshot).is_ok();
            let archived_cards = archive.recent_story_cards(None, 16).await.ok()?;
            let report = ledger
                .compute_weekly_report(
                    1_766_000_000,
                    1_766_010_000,
                    &AuditDriftThresholds::default(),
                )
                .ok()?;
            Some(
                snapshot_valid
                    && !output.published_cards.is_empty()
                    && archived_cards.len() == output.published_cards.len()
                    && report.total_cards == output.published_cards.len() as u64,
            )
        })
    })()
    .unwrap_or(false);

    println!(
        "openscroll-ingest smoke check: wire_jaccard={:.2} (dup={}) | lsh_dedup={} | html_extract={} | stage01_pipeline={} | s_obj={:.2} ({:?}) | numeric_lint={} | m3_edition={}",
        sig_a.jaccard(&sig_b),
        sig_a.is_wire_duplicate(&sig_b, DEFAULT_WIRE_JACCARD_MIN),
        if dedup_ok { "PASS" } else { "FAIL" },
        if html_ok { "PASS" } else { "FAIL" },
        if stage01_ok { "PASS" } else { "FAIL" },
        scored.s_obj,
        scored.verification_tier,
        if lint_ok { "PASS" } else { "FAIL" },
        if m3_edition_ok { "PASS" } else { "FAIL" }
    );
}
