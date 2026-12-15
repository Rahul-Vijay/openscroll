//! OpenScroll Ingest Binary (Stages 01–03):
//! RSS/HTML crawl → MinHash wire dedup → Multilingual clustering → Objective scoring → Grounded 60w synthesis.

use mimalloc::MiMalloc;
use openscroll_core::contracts::RawArticle;
use openscroll_core::geo::GeoNormalizer;
use openscroll_core::lint::verify_numeric_fidelity;
use openscroll_core::masker::EntityMasker;
use openscroll_core::minhash::{DEFAULT_SHINGLE_WORDS, DEFAULT_WIRE_JACCARD_MIN, MinHashSig};
use openscroll_core::registry::{OwnershipGraph, SourceRegistry};
use openscroll_core::scoring::{
    ActionClass, ClusterScoreInput, OutletType, ScoringParams, score_cluster,
};
use openscroll_core::storyline::StorylineConfig;
use openscroll_ingest::cluster::ClusterConfig;
use openscroll_ingest::dedup::{DedupDecision, WireDedupIndex, WireDoc};
use openscroll_ingest::embed::HashProjectionEmbedder;
use openscroll_ingest::html::HtmlExtractor;
use openscroll_ingest::pipeline::{Stage01ArticleOutcome, Stage01Pipeline};

const SOURCES_YAML: &str = include_str!("../../../registries/sources.yaml");
const OWNERSHIP_JSON: &str = include_str!("../../../registries/ownership_graph.json");
const GEO_JSON: &str = include_str!("../../../registries/geo_aliases.json");
const MASK_JSON: &str = include_str!("../../../registries/entity_mask_dict.json");

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("openscroll-ingest {}", env!("CARGO_PKG_VERSION"));
        println!("Stages 01–03 batch worker (Crawl → Dedup → Cluster → Score → Synthesize)\n");
        println!("USAGE:\n  openscroll-ingest [--smoke-test]");
        println!("\nOPTIONS:");
        println!("  --smoke-test, --help, -h");
        println!("\nPIPELINE MODULES:");
        println!("  feed     Async RSS 2.0 / Atom / RSS 1.0 poller with conditional GET and retries");
        println!("  html     Streaming lol_html main-body & citation extractor with bumpalo arena");
        println!("  dedup    32-band × 4-row MinHash LSH wire-copy deduplication pipeline");
        println!("  embed    In-process ONNX BGE-M3 (ort + tokenizers) and offline hash embedders");
        println!("  cluster  usearch I8/B1 HNSW event clustering with Δt ≤ 36h and NER merge guard");
        println!("  pipeline End-to-end Stage 01 dedup → NER/geo → embed → HNSW → storyline worker");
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
            article_id: RawArticle::compute_id("indian_express_india", "https://ie.example/smoke-2"),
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

    println!(
        "openscroll-ingest smoke check: wire_jaccard={:.2} (dup={}) | lsh_dedup={} | html_extract={} | stage01_pipeline={} | s_obj={:.2} ({:?}) | numeric_lint={}",
        sig_a.jaccard(&sig_b),
        sig_a.is_wire_duplicate(&sig_b, DEFAULT_WIRE_JACCARD_MIN),
        if dedup_ok { "PASS" } else { "FAIL" },
        if html_ok { "PASS" } else { "FAIL" },
        if stage01_ok { "PASS" } else { "FAIL" },
        scored.s_obj,
        scored.verification_tier,
        if lint_ok { "PASS" } else { "FAIL" }
    );
}
