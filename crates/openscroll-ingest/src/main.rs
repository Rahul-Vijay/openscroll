//! OpenScroll Ingest Binary (Stages 01–03):
//! RSS/HTML crawl → MinHash wire dedup → Multilingual clustering → Objective scoring → Grounded 60w synthesis.

use mimalloc::MiMalloc;
use openscroll_core::lint::verify_numeric_fidelity;
use openscroll_core::minhash::{DEFAULT_SHINGLE_WORDS, DEFAULT_WIRE_JACCARD_MIN, MinHashSig};
use openscroll_core::scoring::{
    ActionClass, ClusterScoreInput, OutletType, ScoringParams, score_cluster,
};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("openscroll-ingest {}", env!("CARGO_PKG_VERSION"));
        println!("Stages 01–03 batch worker (Crawl → Dedup → Cluster → Score → Synthesize)\n");
        println!("USAGE:\n  openscroll-ingest [--smoke-test]");
        return;
    }

    // Default smoke-test validating Stage 01 MinHash + Stage 02 Scorer + Stage 03 Numeric Lint
    let wire_a = "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00% on Monday morning, reducing floating home loan EMIs and prompting commercial banks to revise fixed deposit yields across all maturities nationwide. Governor officials noted that retail inflation stayed within the 4% target band and projected steady GDP growth through the next fiscal year.";
    let wire_b = "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00% today, reducing floating home loan EMIs and prompting commercial banks to revise fixed deposit yields across all maturities nationwide. Governor officials noted that retail inflation stayed within the 4% target band and projected steady GDP growth through the next fiscal year.";
    let sig_a = MinHashSig::from_text(wire_a, DEFAULT_SHINGLE_WORDS);
    let sig_b = MinHashSig::from_text(wire_b, DEFAULT_SHINGLE_WORDS);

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

    let summary = "RBI cut the repo rate by 25 bps to 6.00%, revising home loan EMIs and bank FD yields.";
    let lint_ok = verify_numeric_fidelity(summary, &[wire_a]).is_ok();

    println!(
        "openscroll-ingest smoke check: wire_jaccard={:.2} (dup={}) | s_obj={:.2} ({:?}) | numeric_lint={}",
        sig_a.jaccard(&sig_b),
        sig_a.is_wire_duplicate(&sig_b, DEFAULT_WIRE_JACCARD_MIN),
        scored.s_obj,
        scored.verification_tier,
        if lint_ok { "PASS" } else { "FAIL" }
    );
}
