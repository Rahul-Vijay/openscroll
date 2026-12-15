//! Milestone 3 Lane 5: End-to-end Stages 01–05 edition compiler.
//!
//! Connects Stage 01 clustering outputs through Stage 02 blind rubric scoring,
//! Stage 03 breaking buffer & grounded synthesis, durable archive persistence,
//! the embedded DuckDB drift audit ledger, and the zero-copy `rkyv`
//! [`EditionSnapshot`] served by `openscroll-serve`.

use std::collections::HashSet;
use std::fmt;
use std::path::Path;

use openscroll_core::contracts::{EventCluster, FramingPerspective, ScoreFlag, StoryCard};
use openscroll_core::geo::GeoNormalizer;
use openscroll_core::lint::Neutralizer;
use openscroll_core::masker::EntityMasker;
use openscroll_core::ranking::{MAX_BLOCK_STORIES, NO_SOURCE_SLOT};
use openscroll_core::registry::{OwnershipGraph, SourceRegistry};
use openscroll_core::scoring::{ActionClass, ScoringParams};
use openscroll_core::snapshot::{
    CardSnapshot, CardSourceSnapshot, EditionSnapshot, FramingPerspectiveSnapshot,
    HotPlaneSnapshot, LoadedEdition, SNAPSHOT_SCHEMA_VERSION, SnapshotError, ZoomBlockSnapshot,
    verification_tier_to_u8,
};
use openscroll_core::storyline::Storyline;
use openscroll_core::vector::pairwise_sim_u8;

use crate::archive::{ArchiveError, ArchiveStore};
use crate::audit::{AuditEntry, AuditError, DriftAuditLedger};
use crate::embed::TextEmbedder;
use crate::llm::LlmClient;
use crate::pipeline::PipelineError;
use crate::synthesize::{
    BlindRubricAudit, BreakingGateConfig, Stage02Context, SynthesisAudit, SynthesisConfig,
    SynthesisContext, SynthesizeError, score_event_cluster, synthesize_story_card,
};

/// Manual error enum covering every stage of end-to-end edition compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditionError {
    Pipeline(PipelineError),
    Synthesize(SynthesizeError),
    Archive(ArchiveError),
    Audit(AuditError),
    Snapshot(SnapshotError),
}

impl fmt::Display for EditionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pipeline(err) => write!(f, "edition pipeline error: {err}"),
            Self::Synthesize(err) => write!(f, "edition synthesis error: {err}"),
            Self::Archive(err) => write!(f, "edition archive error: {err}"),
            Self::Audit(err) => write!(f, "edition audit error: {err}"),
            Self::Snapshot(err) => write!(f, "edition snapshot error: {err}"),
        }
    }
}

impl std::error::Error for EditionError {}

impl From<PipelineError> for EditionError {
    fn from(err: PipelineError) -> Self {
        Self::Pipeline(err)
    }
}

impl From<SynthesizeError> for EditionError {
    fn from(err: SynthesizeError) -> Self {
        Self::Synthesize(err)
    }
}

impl From<ArchiveError> for EditionError {
    fn from(err: ArchiveError) -> Self {
        Self::Archive(err)
    }
}

impl From<AuditError> for EditionError {
    fn from(err: AuditError) -> Self {
        Self::Audit(err)
    }
}

impl From<SnapshotError> for EditionError {
    fn from(err: SnapshotError) -> Self {
        Self::Snapshot(err)
    }
}

/// Configuration for one canonical Zoom-Stack edition block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZoomBlockSpec {
    pub block_id: String,
    pub label: String,
    pub geo_mask: u64,
}

/// Configuration for a single deterministic edition compilation pass.
#[derive(Debug, Clone)]
pub struct EditionCompileConfig {
    pub edition_id: u64,
    pub now_unix: i64,
    pub blocks: Vec<ZoomBlockSpec>,
    pub breaking_gate: BreakingGateConfig,
    pub scoring_params: ScoringParams,
    pub synthesis_config: SynthesisConfig,
}

/// Borrowed dependencies required to compile an edition end-to-end.
pub struct EditionCompileContext<'a> {
    pub sources: &'a SourceRegistry,
    pub ownership: &'a OwnershipGraph,
    pub masker: &'a EntityMasker,
    pub neutralizer: &'a Neutralizer,
    pub llm: &'a dyn LlmClient,
    pub embedder: &'a dyn TextEmbedder,
    pub archive: &'a dyn ArchiveStore,
    pub audit_ledger: &'a mut DriftAuditLedger,
    pub config: &'a EditionCompileConfig,
}

/// Deterministic artifacts emitted by [`compile_edition`].
pub struct CompiledEditionOutput {
    pub snapshot: EditionSnapshot,
    pub published_cards: Vec<StoryCard>,
    pub held_cluster_ids: Vec<u64>,
    pub rubric_audits: Vec<(u64, BlindRubricAudit)>,
    pub synthesis_audits: Vec<(u64, SynthesisAudit)>,
}

struct PublishedCard<'a> {
    card: StoryCard,
    centroid: &'a [f32],
    action_class: ActionClass,
    wire_collapsed_count: u32,
}

/// Builds the canonical OpenScroll Zoom-Stack block list.
///
/// Regional blocks use their single own-region bit so hyperlocal blocks only
/// receive hyperlocal stories (a story carries its own region plus ancestors,
/// so subset matching keeps national stories out of sub-regional blocks).
/// `WORLD` uses `geo_mask == 0` as the catch-all block.
pub fn build_default_zoom_blocks(geo: &GeoNormalizer) -> Vec<ZoomBlockSpec> {
    [
        ("IN-KA-BLR", "Bengaluru"),
        ("IN-AS", "Assam"),
        ("IN", "India"),
        ("SEA", "Southeast Asia"),
        ("WORLD", "World"),
    ]
    .into_iter()
    .map(|(code, label)| ZoomBlockSpec {
        block_id: code.to_string(),
        label: label.to_string(),
        geo_mask: if code == "WORLD" {
            0
        } else {
            geo.region_bit(code).unwrap_or(0)
        },
    })
    .collect()
}

/// Compiles an end-to-end edition from Stage 01 clusters and storylines.
pub async fn compile_edition(
    clusters: &[EventCluster],
    storylines: &[Storyline],
    ctx: &mut EditionCompileContext<'_>,
) -> Result<CompiledEditionOutput, EditionError> {
    let config = ctx.config;
    let mut cluster_refs: Vec<&EventCluster> = clusters.iter().collect();
    cluster_refs.sort_by_key(|cluster| cluster.cluster_id);
    let mut storyline_refs: Vec<&Storyline> = storylines.iter().collect();
    storyline_refs.sort_by_key(|storyline| storyline.storyline_id);

    for cluster in &cluster_refs {
        for article in &cluster.articles {
            ctx.archive.upsert_raw_article(article).await?;
        }
        ctx.archive.upsert_event_cluster(cluster).await?;
    }
    for storyline in &storyline_refs {
        ctx.archive.upsert_storyline(storyline).await?;
    }

    let mut published: Vec<PublishedCard<'_>> = Vec::new();
    let mut held_cluster_ids: Vec<u64> = Vec::new();
    let mut rubric_audits: Vec<(u64, BlindRubricAudit)> = Vec::new();
    let mut synthesis_audits: Vec<(u64, SynthesisAudit)> = Vec::new();

    for cluster in &cluster_refs {
        let stage02 = Stage02Context {
            sources: ctx.sources,
            ownership: ctx.ownership,
            params: &config.scoring_params,
            gate_config: &config.breaking_gate,
            now_unix: config.now_unix,
        };
        let (scored, rubric_audit) = score_event_cluster(
            cluster,
            ctx.masker,
            ctx.llm,
            &config.synthesis_config,
            &stage02,
        )
        .await?;
        let action_class = rubric_audit.rubric.action_class;
        rubric_audits.push((cluster.cluster_id, rubric_audit));

        if scored.flags.contains(&ScoreFlag::BreakingHold) {
            held_cluster_ids.push(cluster.cluster_id);
            continue;
        }

        let synthesis = SynthesisContext {
            sources: ctx.sources,
            llm: ctx.llm,
            embedder: ctx.embedder,
            neutralizer: ctx.neutralizer,
            config: &config.synthesis_config,
            now_unix: config.now_unix,
        };
        let (card, synth_audit) = synthesize_story_card(cluster, &scored, &synthesis).await?;
        ctx.archive.upsert_story_card(&card).await?;
        synthesis_audits.push((cluster.cluster_id, synth_audit));
        published.push(PublishedCard {
            card,
            centroid: cluster.centroid_vec.as_slice(),
            action_class,
            wire_collapsed_count: cluster.wire_collapsed_count,
        });
    }

    let audit_entries: Vec<AuditEntry<'_>> = published
        .iter()
        .map(|item| AuditEntry {
            edition_id: config.edition_id,
            action_class: item.action_class,
            wire_collapsed_count: item.wire_collapsed_count,
            card: &item.card,
        })
        .collect();
    ctx.audit_ledger.record_batch(&audit_entries)?;

    let blocks = config
        .blocks
        .iter()
        .map(|spec| build_block_snapshot(spec, &published))
        .collect();
    let snapshot = EditionSnapshot {
        schema_version: SNAPSHOT_SCHEMA_VERSION,
        edition_id: config.edition_id,
        generated_at_unix: config.now_unix,
        blocks,
    };
    LoadedEdition::from_snapshot(&snapshot)?;

    let published_cards = published.into_iter().map(|item| item.card).collect();
    Ok(CompiledEditionOutput {
        snapshot,
        published_cards,
        held_cluster_ids,
        rubric_audits,
        synthesis_audits,
    })
}

/// Compiles an edition and atomically writes its `.rkyv` snapshot to `out_path`.
pub async fn compile_and_write_edition(
    clusters: &[EventCluster],
    storylines: &[Storyline],
    ctx: &mut EditionCompileContext<'_>,
    out_path: impl AsRef<Path>,
) -> Result<CompiledEditionOutput, EditionError> {
    let output = compile_edition(clusters, storylines, ctx).await?;
    output.snapshot.write_atomic(out_path)?;
    Ok(output)
}

fn build_block_snapshot(
    spec: &ZoomBlockSpec,
    published: &[PublishedCard<'_>],
) -> ZoomBlockSnapshot {
    let mut selected: Vec<&PublishedCard<'_>> = published
        .iter()
        .filter(|item| {
            spec.geo_mask == 0 || (item.card.geo_mask & spec.geo_mask) == spec.geo_mask
        })
        .collect();
    selected.sort_by(|left, right| {
        right
            .card
            .score
            .s_obj
            .total_cmp(&left.card.score.s_obj)
            .then_with(|| left.card.story_id.cmp(&right.card.story_id))
    });
    selected.truncate(MAX_BLOCK_STORIES);

    let centroids: Vec<&[f32]> = selected.iter().map(|item| item.centroid).collect();
    let sim_u8 = pairwise_sim_u8(&centroids);

    let count = selected.len();
    let mut story_ids = Vec::with_capacity(count);
    let mut s_obj = Vec::with_capacity(count);
    let mut freshness = Vec::with_capacity(count);
    let mut geo_mask = Vec::with_capacity(count);
    let mut topic_id = Vec::with_capacity(count);
    let mut controversy_id = Vec::with_capacity(count);
    let mut emergency_flag = Vec::with_capacity(count);
    let mut cards = Vec::with_capacity(count);

    for item in &selected {
        let card = &item.card;
        story_ids.push(card.story_id);
        s_obj.push(card.score.s_obj);
        freshness.push(card.score.freshness);
        geo_mask.push(card.geo_mask);
        topic_id.push(card.topic_id);
        controversy_id.push(card.controversy_id);
        emergency_flag.push(u8::from(card.score.emergency_eligible));
        cards.push(build_card_snapshot(card, item.wire_collapsed_count));
    }

    ZoomBlockSnapshot {
        block_id: spec.block_id.clone(),
        label: spec.label.clone(),
        geo_mask: spec.geo_mask,
        hot_plane: HotPlaneSnapshot {
            story_ids,
            s_obj,
            freshness,
            geo_mask,
            topic_id,
            controversy_id,
            emergency_flag,
            primary_source_slot: vec![NO_SOURCE_SLOT; count],
            sim_u8,
        },
        cards,
    }
}

fn build_card_snapshot(card: &StoryCard, wire_collapsed_count: u32) -> CardSnapshot {
    let distinct_parent_groups: HashSet<&str> = card
        .sources
        .iter()
        .map(|source| source.parent_group.trim())
        .filter(|group| !group.is_empty())
        .collect();
    let parent_group_count = u16::try_from(distinct_parent_groups.len()).unwrap_or(u16::MAX);
    let wire_collapsed_count_clamped = u16::try_from(wire_collapsed_count).unwrap_or(u16::MAX);

    CardSnapshot {
        story_id: card.story_id,
        headline_neutral: card.headline_neutral.clone(),
        summary_60w: card.summary_60w.clone(),
        word_count: card.word_count,
        verification_tier: verification_tier_to_u8(card.badge),
        evidence_gap: card.evidence_gap.clone(),
        d_frame: card.d_frame,
        livelihood: card.score.livelihood,
        evidence: card.score.evidence,
        breadth_norm: card.score.breadth_norm,
        s_obj: card.score.s_obj,
        freshness: card.score.freshness,
        rumor_capped: card.score.rumor_capped,
        under_reported_boosted: card.score.under_reported_boosted,
        emergency_eligible: card.score.emergency_eligible,
        parent_group_count,
        wire_collapsed_count: wire_collapsed_count_clamped,
        primary_region: card.primary_region.clone(),
        sources: card
            .sources
            .iter()
            .map(|source| CardSourceSnapshot {
                source_id: source.source_id.clone(),
                source_name: source.source_name.clone(),
                parent_group: source.parent_group.clone(),
                url: source.url.clone(),
            })
            .collect(),
        framing_perspectives: card
            .framing_perspectives
            .iter()
            .map(
                |perspective: &FramingPerspective| FramingPerspectiveSnapshot {
                    outlet_name: perspective.outlet_name.clone(),
                    focus_summary: perspective.focus_summary.clone(),
                    source_url: perspective.source_url.clone(),
                },
            )
            .collect(),
        published_at_unix: card.published_at,
        updated_at_unix: card.updated_at,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::path::PathBuf;
    use std::pin::Pin;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use duckdb::Connection;
    use serde_json::{Value, json};

    use openscroll_core::contracts::{GeoScope, RawArticle, StoryCard};
    use openscroll_core::ranking::{MAX_TOPICS, UserProfileBin};
    use openscroll_core::registry::{OwnershipGraph, SourceRegistry};
    use openscroll_core::scoring::VerificationTier;
    use openscroll_core::snapshot::{build_why_ranked_trace, rank_archived_block};
    use openscroll_core::storyline::StorylineConfig;

    use crate::archive::InMemoryArchive;
    use crate::audit::AuditDriftThresholds;
    use crate::cluster::ClusterConfig;
    use crate::embed::HashProjectionEmbedder;
    use crate::llm::{LlmError, LlmRequest, LlmResponse};
    use crate::pipeline::{Stage01ArticleOutcome, Stage01Pipeline};
    use crate::synthesize::{BreakingGateConfig, SynthesisConfig};

    const SOURCES_YAML: &str = include_str!("../../../registries/sources.yaml");
    const OWNERSHIP_JSON: &str = include_str!("../../../registries/ownership_graph.json");
    const GEO_JSON: &str = include_str!("../../../registries/geo_aliases.json");
    const MASK_JSON: &str = include_str!("../../../registries/entity_mask_dict.json");
    const NEUTRAL_JSON: &str = include_str!("../../../registries/neutral_verbs.json");

    const RBI_SUMMARY: &str = "The Reserve Bank of India cut the repo rate by 25 basis points to 6.00 percent on Monday, a decision that lowers home loan interest costs for borrowers across the country while banks adjust deposit rates and lending terms for customers nationwide today, and financial planners review household budgets and savings plans carefully after the announcement.";
    const ASSAM_SUMMARY: &str = "District disaster teams deployed rescue boats across Guwahati and low-lying Assam districts after continuous monsoon rainfall pushed Brahmaputra river gauges above the danger mark while relief wards opened shelters for displaced families and local agencies coordinated drinking water medical supplies emergency food distribution and temporary sanitation facilities across affected villages today.";
    const UNVERIFIED_SUMMARY: &str = "Opposition groups shared a viral video online claiming a state minister approved a disputed land transfer without public records while civic organizations and independent observers requested an official inquiry and independent verification of the recording before any administrative action is taken by state authorities and public representatives across the region today.";

    struct KeywordLlm {
        requests: Mutex<Vec<LlmRequest>>,
    }

    impl KeywordLlm {
        fn new() -> Self {
            Self {
                requests: Mutex::new(Vec::new()),
            }
        }

        fn requests(&self) -> Vec<LlmRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl LlmClient for KeywordLlm {
        fn complete<'a>(
            &'a self,
            request: &'a LlmRequest,
        ) -> Pin<Box<dyn Future<Output = Result<LlmResponse, LlmError>> + Send + 'a>> {
            self.requests.lock().unwrap().push(request.clone());
            let content = scripted_response(request);
            Box::pin(async move {
                Ok(LlmResponse {
                    content,
                    model: "offline-keyword-mock".to_string(),
                    usage: None,
                })
            })
        }
    }

    fn scripted_response(request: &LlmRequest) -> String {
        let system = request
            .messages
            .first()
            .map(|message| message.content.as_str())
            .unwrap_or("");
        let user_text = request
            .messages
            .iter()
            .filter(|message| message.role == "user")
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
            .to_ascii_lowercase();
        let story = if user_text.contains("repo rate") {
            "rbi"
        } else if user_text.contains("floodwaters") {
            "assam"
        } else if user_text.contains("skybridge") {
            "breaking"
        } else if user_text.contains("viral video") {
            "unverified"
        } else {
            "unknown"
        };

        if system.contains("rubric extractor") {
            match story {
                "rbi" => rubric_json(9.0, 8.5, "Enacted", 6.8),
                "assam" => rubric_json(9.5, 8.8, "Enacted", 8.8),
                "breaking" => rubric_json(5.0, 5.0, "Enacted", 6.0),
                "unverified" => rubric_json(9.0, 9.0, "Enacted", 2.0),
                other => panic!("unexpected rubric story selector: {other}"),
            }
        } else if system.contains("claim-matrix") {
            match story {
                "rbi" => claim_matrix_json(
                    vec![
                        json!({
                            "outlet_name": "Reserve Bank of India",
                            "parent_group": "official_rbi",
                            "focus_summary": "RBI monetary policy repo rate inflation bond yields and bank deposit lending margins",
                            "source_url": "https://rbi.org.in/m3-repo-cut"
                        }),
                        json!({
                            "outlet_name": "The Hindu",
                            "parent_group": "grp_hindu",
                            "focus_summary": "flood relief camps displaced Assam families drinking water medical supplies",
                            "source_url": "https://thehindu.com/m3-rbi-reaction"
                        }),
                    ],
                    None,
                    "Corroborated",
                ),
                "assam" => claim_matrix_json(Vec::new(), None, "Corroborated"),
                "unverified" => claim_matrix_json(
                    Vec::new(),
                    Some("Evidence Gap: viral video claim lacks independent corroboration."),
                    "Unverified",
                ),
                other => panic!("unexpected claim-matrix story selector: {other}"),
            }
        } else {
            match story {
                "rbi" => draft_json("RBI cuts repo rate by 25 bps", RBI_SUMMARY),
                "assam" => draft_json("Assam flood relief operations continue", ASSAM_SUMMARY),
                "unverified" => {
                    draft_json("Viral video claim remains unverified", UNVERIFIED_SUMMARY)
                }
                other => panic!("unexpected synthesis story selector: {other}"),
            }
        }
    }

    fn rubric_json(
        domain_score: f32,
        population_scale: f32,
        action_class: &str,
        evidence_score: f32,
    ) -> String {
        json!({
            "domain_score": domain_score,
            "population_scale": population_scale,
            "action_class": action_class,
            "evidence_score": evidence_score,
            "gravity_half_life_hours": 8.0,
            "gravity_exponent": 1.5
        })
        .to_string()
    }

    fn claim_matrix_json(framings: Vec<Value>, evidence_gap: Option<&str>, status: &str) -> String {
        json!({
            "corroborated_facts": ["Official records and independent outlets describe the reported development."],
            "unverified_claims": [],
            "official_counter_records": [],
            "evidence_gap": evidence_gap,
            "claim_tracker_status": status,
            "outlet_framings": framings
        })
        .to_string()
    }

    fn draft_json(headline: &str, summary: &str) -> String {
        json!({
            "headline_neutral": headline,
            "summary_60w": summary
        })
        .to_string()
    }

    fn raw_article(
        source_id: &str,
        url: &str,
        published_at: i64,
        title: &str,
        body_text: &str,
    ) -> RawArticle {
        RawArticle {
            article_id: RawArticle::compute_id(source_id, url),
            source_id: source_id.to_string(),
            url: url.to_string(),
            lang: "en".to_string(),
            published_at,
            title: title.to_string(),
            body_text: body_text.to_string(),
            citations: Vec::new(),
        }
    }

    fn registries() -> (SourceRegistry, OwnershipGraph, GeoNormalizer, EntityMasker) {
        (
            SourceRegistry::from_yaml_str(SOURCES_YAML).expect("sources"),
            OwnershipGraph::from_json_str(OWNERSHIP_JSON).expect("ownership"),
            GeoNormalizer::from_json_str(GEO_JSON).expect("geo"),
            EntityMasker::from_json_str(MASK_JSON).expect("masker"),
        )
    }

    fn temp_path(label: &str, ext: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "openscroll-m3-edition-{label}-{}-{nanos}-{seq}.{ext}",
            std::process::id()
        ))
    }

    fn expect_new_cluster(outcome: Stage01ArticleOutcome) -> u64 {
        match outcome {
            Stage01ArticleOutcome::Clustered {
                decision: crate::cluster::ClusterDecision::NewCluster { cluster_id },
                ..
            } => cluster_id,
            other => panic!("expected new cluster, got {other:?}"),
        }
    }

    fn expect_merged_cluster(outcome: Stage01ArticleOutcome) -> u64 {
        match outcome {
            Stage01ArticleOutcome::Clustered {
                decision: crate::cluster::ClusterDecision::MergedInto { cluster_id, .. },
                ..
            } => cluster_id,
            other => panic!("expected merged cluster, got {other:?}"),
        }
    }

    fn find_card(cards: &[StoryCard], story_id: u64) -> &StoryCard {
        cards
            .iter()
            .find(|card| card.story_id == story_id)
            .expect("published card present")
    }

    #[tokio::test]
    async fn end_to_end_stages_01_through_05_archive_audit_snapshot_and_ranking() {
        let (sources, ownership, geo, masker) = registries();
        let mut pipeline = Stage01Pipeline::new(
            sources,
            ownership,
            geo.clone(),
            masker.clone(),
            HashProjectionEmbedder::default(),
            ClusterConfig::default(),
            StorylineConfig::default(),
        )
        .expect("pipeline initializes");

        let now = 1_800_003_600_i64;
        let base_time = now - 3_600;
        let breaking_time = now - 30;

        // 1. RBI repo rate cut: official primary + national daily + syndicated wire copy.
        let rbi_cluster_id = expect_new_cluster(
            pipeline
                .ingest_article(raw_article(
                    "rbi_press",
                    "https://rbi.org.in/m3-repo-cut",
                    base_time,
                    "RBI cuts repo rate by 25 bps to 6.00%",
                    "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00 percent on Monday, lowering floating home loan EMIs and prompting commercial banks to revise fixed deposit yields across all maturities nationwide.",
                ))
                .expect("rbi primary"),
        );
        let hindu_merge = expect_merged_cluster(
            pipeline
                .ingest_article(raw_article(
                    "the_hindu_national",
                    "https://thehindu.com/m3-rbi-reaction",
                    base_time + 60,
                    "RBI repo rate cut lowers home loan EMIs across banks",
                    "The Reserve Bank of India Monetary Policy Committee reduced the repo rate by 25 bps to 6.00 percent on Monday, lowering floating home loan EMIs while prompting commercial banks to revise fixed deposit yields for retail savers nationwide.",
                ))
                .expect("rbi hindu"),
        );
        assert_eq!(hindu_merge, rbi_cluster_id);
        match pipeline
            .ingest_article(raw_article(
                "indian_express_india",
                "https://indianexpress.com/m3-rbi-wire",
                base_time + 120,
                "RBI cuts repo rate by 25 bps to 6.00%",
                "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00 percent today, lowering floating home loan EMIs and prompting commercial banks to revise fixed deposit yields across all maturities nationwide.",
            ))
            .expect("rbi wire")
        {
            Stage01ArticleOutcome::CollapsedWireCopy {
                cluster_id,
                jaccard,
                ..
            } => {
                assert_eq!(cluster_id, Some(rbi_cluster_id));
                assert!(jaccard >= 0.72, "jaccard={jaccard}");
            }
            other => panic!("expected wire collapse, got {other:?}"),
        }

        // 2. Assam flood relief emergency: local outlet + official primary advisory.
        let assam_cluster_id = expect_new_cluster(
            pipeline
                .ingest_article(raw_article(
                    "assam_tribune",
                    "https://assamtribune.com/m3-flood-relief",
                    base_time + 200,
                    "Brahmaputra floodwaters inundate Guwahati relief wards in Assam",
                    "District disaster teams deployed rescue boats across Guwahati and low-lying Assam districts after continuous monsoon rainfall pushed Brahmaputra river gauges above the danger mark while relief wards opened shelters and distributed emergency supplies.",
                ))
                .expect("assam tribune"),
        );
        let assam_merge = expect_merged_cluster(
            pipeline
                .ingest_article(raw_article(
                    "rbi_press",
                    "https://rbi.org.in/m3-assam-relief-advisory",
                    base_time + 260,
                    "Official flood relief advisory for Assam",
                    "District disaster response teams deployed rescue boats across Guwahati and low-lying Assam districts after sustained monsoon rainfall pushed Brahmaputra river gauges above the danger mark while relief wards opened shelters and handed out emergency supplies.",
                ))
                .expect("assam advisory"),
        );
        assert_eq!(assam_merge, assam_cluster_id);

        // 3. Single-outlet fresh breaking report: held by the Stage 03 breaking buffer.
        let breaking_cluster_id = expect_new_cluster(
            pipeline
                .ingest_article(raw_article(
                    "the_hindu_blr",
                    "https://thehindu.com/blr/m3-skybridge",
                    breaking_time,
                    "Skybridge opens at Bengaluru metro station",
                    "The Bengaluru Metro Rail Corporation inaugurated a new skybridge connecting the Indiranagar station concourse with adjacent bus bays and pedestrian walkways for daily commuters in Bengaluru.",
                ))
                .expect("breaking report"),
        );

        // 4. Unverified claim: two independent groups, low evidence, talk/reaction.
        let unverified_cluster_id = expect_new_cluster(
            pipeline
                .ingest_article(raw_article(
                    "the_hindu_national",
                    "https://thehindu.com/m3-viral-claim",
                    base_time + 400,
                    "Viral video claims minister approved land transfer",
                    "A viral video circulating online claims a state minister approved a disputed land transfer without public records while opposition supporters shared clips and demanded an official inquiry into the recorded approval process.",
                ))
                .expect("unverified hindu"),
        );
        let unverified_merge = expect_merged_cluster(
            pipeline
                .ingest_article(raw_article(
                    "indian_express_india",
                    "https://indianexpress.com/m3-viral-claim",
                    base_time + 460,
                    "Viral video sparks probe demands over land transfer",
                    "A viral video circulating online claims a state minister approved a disputed land transfer without public records as opposition critics circulated clips and demanded an official inquiry into the recorded approval process.",
                ))
                .expect("unverified express"),
        );
        assert_eq!(unverified_merge, unverified_cluster_id);

        let clusters = pipeline.export_clusters().expect("export clusters");
        assert_eq!(clusters.len(), 4);
        let decisions = pipeline.sync_storylines().expect("sync storylines");
        assert_eq!(decisions.len(), 4);
        let storylines: Vec<Storyline> = pipeline.storylines().into_iter().cloned().collect();
        assert_eq!(storylines.len(), 4);

        let archive = InMemoryArchive::new();
        let mut ledger = DriftAuditLedger::open_in_memory().expect("open audit ledger");
        let neutralizer = Neutralizer::from_json_str(NEUTRAL_JSON).expect("neutralizer");
        let llm = KeywordLlm::new();
        let blocks = build_default_zoom_blocks(pipeline.geo());
        let assam_mask = pipeline.geo().region_mask("IN-AS").expect("Assam mask");
        let assam_bit = pipeline.geo().region_bit("IN-AS").expect("Assam bit");
        let blr_bit = pipeline.geo().region_bit("IN-KA-BLR").expect("BLR bit");
        let india_bit = pipeline.geo().region_bit("IN").expect("India bit");
        let world_block = blocks
            .iter()
            .find(|block| block.block_id == "WORLD")
            .expect("WORLD block");
        assert_eq!(world_block.geo_mask, 0);
        let assam_block_spec = blocks
            .iter()
            .find(|block| block.block_id == "IN-AS")
            .expect("IN-AS block");
        assert_eq!(assam_block_spec.geo_mask, assam_bit);
        let blr_block_spec = blocks
            .iter()
            .find(|block| block.block_id == "IN-KA-BLR")
            .expect("IN-KA-BLR block");
        assert_eq!(blr_block_spec.geo_mask, blr_bit);
        let india_block_spec = blocks
            .iter()
            .find(|block| block.block_id == "IN")
            .expect("IN block");
        assert_eq!(india_block_spec.geo_mask, india_bit);

        let config = EditionCompileConfig {
            edition_id: 77,
            now_unix: now,
            blocks,
            breaking_gate: BreakingGateConfig::default(),
            scoring_params: ScoringParams::default(),
            synthesis_config: SynthesisConfig::default(),
        };
        let out_path = temp_path("full", "rkyv");
        let _ = std::fs::remove_file(&out_path);
        let output = {
            let mut context = EditionCompileContext {
                sources: pipeline.sources(),
                ownership: pipeline.ownership(),
                masker: &masker,
                neutralizer: &neutralizer,
                llm: &llm,
                embedder: pipeline.embedder(),
                archive: &archive,
                audit_ledger: &mut ledger,
                config: &config,
            };
            compile_and_write_edition(&clusters, &storylines, &mut context, &out_path)
                .await
                .expect("edition compile succeeds")
        };

        assert_eq!(output.held_cluster_ids, vec![breaking_cluster_id]);
        assert_eq!(output.rubric_audits.len(), 4);
        assert_eq!(output.synthesis_audits.len(), 3);
        assert_eq!(output.published_cards.len(), 3);
        assert_eq!(output.snapshot.schema_version, SNAPSHOT_SCHEMA_VERSION);
        assert_eq!(output.snapshot.edition_id, 77);
        assert_eq!(output.snapshot.generated_at_unix, now);
        assert_eq!(output.snapshot.blocks.len(), 5);

        let rbi_card = find_card(&output.published_cards, rbi_cluster_id);
        assert_eq!(rbi_card.badge, VerificationTier::Verified);
        assert_eq!(rbi_card.sources.len(), 2);
        assert!(rbi_card.should_show_framing());
        assert!(
            rbi_card.d_frame >= openscroll_core::contracts::FRAMING_DIVERGENCE_THRESHOLD,
            "d_frame={}",
            rbi_card.d_frame
        );
        assert_eq!(rbi_card.framing_perspectives.len(), 2);

        let assam_card = find_card(&output.published_cards, assam_cluster_id);
        assert_eq!(assam_card.badge, VerificationTier::Verified);
        assert!(assam_card.score.under_reported_boosted);
        assert!(assam_card.score.emergency_eligible);
        assert!(assam_card.score.breadth_norm >= 6.5);
        assert_eq!(assam_card.primary_region, "IN-AS");
        assert_ne!(assam_card.geo_mask & assam_mask, 0);

        let unverified_card = find_card(&output.published_cards, unverified_cluster_id);
        assert_eq!(unverified_card.badge, VerificationTier::UnverifiedClaim);
        assert!(unverified_card.score.rumor_capped);
        assert!((unverified_card.score.s_obj - 4.5).abs() < 1e-6);
        let evidence_gap = unverified_card
            .evidence_gap
            .as_deref()
            .expect("explicit evidence gap");
        assert!(evidence_gap.contains("Evidence Gap"), "gap={evidence_gap}");

        let synthesis_requests = llm.requests();
        assert!(!synthesis_requests.is_empty());
        assert!(
            synthesis_requests
                .iter()
                .all(|request| request.temperature == 0.0 && request.json_mode)
        );
        let breaking_requests = synthesis_requests
            .iter()
            .filter(|request| {
                request
                    .messages
                    .iter()
                    .any(|message| message.content.to_ascii_lowercase().contains("skybridge"))
            })
            .count();
        assert_eq!(breaking_requests, 1);

        // Exact regional isolation: hyperlocal blocks only hold hyperlocal stories.
        let snapshot_story_ids = |block_id: &str| -> Vec<u64> {
            output
                .snapshot
                .blocks
                .iter()
                .find(|block| block.block_id == block_id)
                .unwrap_or_else(|| panic!("missing snapshot block {block_id}"))
                .cards
                .iter()
                .map(|card| card.story_id)
                .collect()
        };
        assert_eq!(snapshot_story_ids("IN-AS"), vec![assam_cluster_id]);
        assert!(snapshot_story_ids("IN-KA-BLR").is_empty());
        assert!(snapshot_story_ids("SEA").is_empty());
        let india_snapshot_ids = snapshot_story_ids("IN");
        assert_eq!(india_snapshot_ids.len(), 3);
        for expected in [rbi_cluster_id, assam_cluster_id, unverified_cluster_id] {
            assert!(
                india_snapshot_ids.contains(&expected),
                "IN block missing story {expected}"
            );
        }
        let world_snapshot_ids = snapshot_story_ids("WORLD");
        assert_eq!(world_snapshot_ids.len(), 3);
        for expected in [rbi_cluster_id, assam_cluster_id, unverified_cluster_id] {
            assert!(
                world_snapshot_ids.contains(&expected),
                "WORLD block missing story {expected}"
            );
        }

        // Snapshot hot planes and card projections.
        let world_snapshot = output
            .snapshot
            .blocks
            .iter()
            .find(|block| block.block_id == "WORLD")
            .expect("WORLD snapshot");
        assert_eq!(world_snapshot.cards.len(), 3);
        assert!(
            world_snapshot
                .cards
                .iter()
                .all(|card| { card.story_id != breaking_cluster_id })
        );
        for block in &output.snapshot.blocks {
            assert!(block.cards.len() <= MAX_BLOCK_STORIES);
            assert!(
                block
                    .cards
                    .iter()
                    .all(|card| card.story_id != breaking_cluster_id)
            );
            assert_eq!(block.hot_plane.story_ids.len(), block.cards.len());
            assert_eq!(
                block.hot_plane.sim_u8.len(),
                block.cards.len() * block.cards.len()
            );
        }
        let assam_snapshot_card = world_snapshot
            .cards
            .iter()
            .find(|card| card.story_id == assam_cluster_id)
            .expect("Assam snapshot card");
        assert!(assam_snapshot_card.emergency_eligible);
        assert!(assam_snapshot_card.under_reported_boosted);
        assert_eq!(assam_snapshot_card.verification_tier, 0);
        assert_eq!(assam_snapshot_card.parent_group_count, 2);
        let unverified_snapshot_card = world_snapshot
            .cards
            .iter()
            .find(|card| card.story_id == unverified_cluster_id)
            .expect("unverified snapshot card");
        assert_eq!(unverified_snapshot_card.verification_tier, 2);
        assert!(unverified_snapshot_card.rumor_capped);
        assert!((unverified_snapshot_card.s_obj - 4.5).abs() < 1e-6);
        let rbi_snapshot_card = world_snapshot
            .cards
            .iter()
            .find(|card| card.story_id == rbi_cluster_id)
            .expect("RBI snapshot card");
        assert_eq!(rbi_snapshot_card.wire_collapsed_count, 1);
        assert_eq!(rbi_snapshot_card.parent_group_count, 2);
        assert_eq!(rbi_snapshot_card.framing_perspectives.len(), 2);

        // Archive persistence: raw articles, clusters, storylines, and published cards.
        for cluster in &clusters {
            assert_eq!(
                archive.event_cluster(cluster.cluster_id),
                Some(cluster.clone())
            );
            for article in &cluster.articles {
                assert_eq!(
                    archive.raw_article(article.article_id),
                    Some(article.clone())
                );
            }
        }
        for storyline in &storylines {
            assert_eq!(
                archive.storyline(storyline.storyline_id),
                Some(storyline.clone())
            );
        }
        for card in &output.published_cards {
            assert_eq!(
                archive
                    .get_story_card(card.story_id)
                    .await
                    .expect("get card"),
                Some(card.clone())
            );
        }
        assert_eq!(
            archive
                .get_story_card(breaking_cluster_id)
                .await
                .expect("held card"),
            None
        );
        let rbi_cluster = clusters
            .iter()
            .find(|cluster| cluster.cluster_id == rbi_cluster_id)
            .expect("RBI cluster");
        let hits = archive
            .find_similar_clusters(&rbi_cluster.centroid_vec, 0, 10)
            .await
            .expect("similar clusters");
        assert_eq!(hits.len(), 4);
        assert_eq!(hits[0].cluster_id, rbi_cluster_id);
        assert!((hits[0].cosine_similarity - 1.0).abs() < 1e-4);
        assert!(hits.iter().any(|hit| hit.cluster_id == breaking_cluster_id));

        // Embedded DuckDB drift audit report + Parquet export.
        let window_start = now - 7_200;
        let window_end = now + 7_200;
        let report = ledger
            .compute_weekly_report(window_start, window_end, &AuditDriftThresholds::default())
            .expect("weekly report");
        assert_eq!(report.total_cards, 3);
        assert!((report.rumor_cap_rate - (1.0 / 3.0)).abs() < 1e-9);
        assert!((report.under_reported_boost_rate - (1.0 / 3.0)).abs() < 1e-9);
        assert_eq!(report.total_wire_collapsed, 1);
        let assam_slice = report
            .regional_distribution
            .iter()
            .find(|slice| slice.region == "IN-AS")
            .expect("IN-AS slice");
        assert_eq!(assam_slice.card_count, 1);
        assert_eq!(assam_slice.under_reported_boosted_count, 1);
        let india_slice = report
            .regional_distribution
            .iter()
            .find(|slice| slice.region == "IN")
            .expect("IN slice");
        assert_eq!(india_slice.card_count, 2);
        assert_eq!(india_slice.under_reported_boosted_count, 0);

        let parquet_path = temp_path("export", "parquet");
        let _ = std::fs::remove_file(&parquet_path);
        let exported = ledger
            .export_window_parquet(window_start, window_end, &parquet_path)
            .expect("export parquet");
        assert_eq!(exported, 3);
        let metadata = std::fs::metadata(&parquet_path).expect("parquet metadata");
        assert!(metadata.len() > 0);
        let parquet_str = parquet_path.to_str().expect("utf8 parquet path");
        let reader = Connection::open_in_memory().expect("open duckdb reader");
        let mut count_stmt = reader
            .prepare(&format!(
                "SELECT COUNT(*)::BIGINT FROM read_parquet('{parquet_str}')"
            ))
            .expect("prepare parquet count");
        let parquet_count: i64 = count_stmt
            .query_row([], |row| row.get(0))
            .expect("query parquet count");
        assert_eq!(parquet_count, 3);

        // Zero-copy snapshot reload + Stage 04/05 ranking over archived bytes.
        let loaded = LoadedEdition::from_file(&out_path).expect("load snapshot file");
        let archived = loaded.archived();
        assert_eq!(archived.edition_id, 77);
        assert_eq!(archived.blocks.len(), 5);
        let archived_block = |block_id: &str| {
            archived
                .blocks
                .iter()
                .find(|block| block.block_id.as_str() == block_id)
                .unwrap_or_else(|| panic!("missing archived block {block_id}"))
        };
        assert_eq!(archived_block("IN-AS").cards.len(), 1);
        assert!(archived_block("IN-KA-BLR").cards.is_empty());
        assert!(archived_block("SEA").cards.is_empty());
        assert_eq!(archived_block("IN").cards.len(), 3);
        assert_eq!(archived_block("WORLD").cards.len(), 3);
        let india_block = archived_block("IN");

        let assam_user = UserProfileBin {
            user_id: 42,
            zoom_masks: [assam_bit, 0, 0, 0, 0],
            ..UserProfileBin::default()
        };
        let role_fit = [7.0_f32; MAX_TOPICS];
        let mut ranked = Vec::new();
        rank_archived_block(
            india_block,
            &assam_user,
            assam_bit,
            &role_fit,
            0.72,
            5,
            &mut ranked,
        );
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0].story_id, assam_cluster_id);
        assert!(ranked[0].pinned_emergency);
        assert!(ranked.iter().any(|slot| slot.story_id == rbi_cluster_id));
        assert!(
            ranked
                .iter()
                .any(|slot| slot.story_id == unverified_cluster_id)
        );
        let trace = build_why_ranked_trace(1, &ranked[0], &india_block.cards[ranked[0].index]);
        assert_eq!(trace.rank, 1);
        assert!(trace.pinned_emergency);
        assert!(trace.explanation.contains("Emergency pin"));
        assert!(trace.explanation.contains("Under-reported"));
        assert!((trace.obj_contribution - 0.45 * trace.s_obj).abs() < 1e-5);
        assert!((trace.fit_contribution - 0.35 * trace.s_fit).abs() < 1e-5);
        assert!((trace.freshness_contribution - 2.0 * trace.freshness).abs() < 1e-5);

        // A Bengaluru user on the same IN block does not get Assam's emergency pinned.
        let blr_user = UserProfileBin {
            user_id: 43,
            zoom_masks: [blr_bit, 0, 0, 0, 0],
            ..UserProfileBin::default()
        };
        let mut blr_ranked = Vec::new();
        rank_archived_block(
            india_block,
            &blr_user,
            blr_bit,
            &role_fit,
            0.72,
            5,
            &mut blr_ranked,
        );
        assert_eq!(blr_ranked.len(), 3);
        let blr_assam_slot = blr_ranked
            .iter()
            .find(|slot| slot.story_id == assam_cluster_id)
            .expect("Assam slot for Bengaluru user");
        assert!(!blr_assam_slot.pinned_emergency);

        // Private topic multiplier isolation between two users (∇_global = 0).
        let rbi_topic = rbi_card.topic_id as usize;
        let plain_user = assam_user;
        let mut boosted_user = assam_user;
        boosted_user.apply_private_feedback(rbi_topic, 80, false);
        assert_eq!(plain_user.topic_mults_q100[rbi_topic], 100);
        assert_eq!(boosted_user.topic_mults_q100[rbi_topic], 180);

        let mut plain_ranked = Vec::new();
        rank_archived_block(
            india_block,
            &plain_user,
            assam_bit,
            &role_fit,
            0.72,
            5,
            &mut plain_ranked,
        );
        let mut boosted_ranked = Vec::new();
        rank_archived_block(
            india_block,
            &boosted_user,
            assam_bit,
            &role_fit,
            0.72,
            5,
            &mut boosted_ranked,
        );
        let plain_slot = plain_ranked
            .iter()
            .find(|slot| slot.story_id == rbi_cluster_id)
            .expect("plain RBI slot");
        let boosted_slot = boosted_ranked
            .iter()
            .find(|slot| slot.story_id == rbi_cluster_id)
            .expect("boosted RBI slot");
        assert!((plain_slot.topic_mult - 1.0).abs() < 1e-6);
        assert!((boosted_slot.topic_mult - 1.8).abs() < 1e-6);
        assert!(boosted_slot.s_fit > plain_slot.s_fit);
        assert_eq!(plain_user.topic_mults_q100[rbi_topic], 100);
        for (topic_idx, &mult) in boosted_user.topic_mults_q100.iter().enumerate() {
            if topic_idx != rbi_topic {
                assert_eq!(mult, 100, "topic {topic_idx} leaked multiplier");
            }
        }

        let _ = std::fs::remove_file(&out_path);
        let _ = std::fs::remove_file(&parquet_path);
    }

    fn manual_cluster(
        cluster_id: u64,
        articles: Vec<RawArticle>,
        region: &str,
        geo_mask: u64,
        centroid: Vec<f32>,
        last_material_update_at: i64,
    ) -> EventCluster {
        EventCluster {
            cluster_id,
            articles,
            wire_collapsed_count: 0,
            parent_groups: Vec::new(),
            outlet_types: Vec::new(),
            geo_scope: GeoScope {
                primary_region: region.to_string(),
                region_ids: vec![region.to_string()],
                geo_mask,
            },
            entities: Vec::new(),
            centroid_vec: centroid,
            last_material_update_at,
        }
    }

    #[tokio::test]
    async fn all_held_clusters_produce_valid_empty_snapshot() {
        let (sources, ownership, geo, masker) = registries();
        let article = raw_article(
            "the_hindu_blr",
            "https://thehindu.com/blr/m3-held-breaking",
            1_800_000_000,
            "Skybridge opens at Bengaluru metro station",
            "The Bengaluru Metro Rail Corporation inaugurated a new skybridge connecting Indiranagar station with bus bays and walkways for daily commuters.",
        );
        let held_cluster = manual_cluster(
            11,
            vec![article],
            "IN-KA-BLR",
            geo.region_mask("IN-KA-BLR").expect("BLR mask"),
            vec![0.5, 0.5],
            1_800_000_000,
        );
        let archive = InMemoryArchive::new();
        let mut ledger = DriftAuditLedger::open_in_memory().expect("open audit ledger");
        let neutralizer = Neutralizer::from_json_str(NEUTRAL_JSON).expect("neutralizer");
        let llm = KeywordLlm::new();
        let embedder = HashProjectionEmbedder::default();
        let config = EditionCompileConfig {
            edition_id: 5,
            now_unix: 1_800_000_030,
            blocks: build_default_zoom_blocks(&geo),
            breaking_gate: BreakingGateConfig::default(),
            scoring_params: ScoringParams::default(),
            synthesis_config: SynthesisConfig::default(),
        };
        let mut context = EditionCompileContext {
            sources: &sources,
            ownership: &ownership,
            masker: &masker,
            neutralizer: &neutralizer,
            llm: &llm,
            embedder: &embedder,
            archive: &archive,
            audit_ledger: &mut ledger,
            config: &config,
        };
        let output = compile_edition(std::slice::from_ref(&held_cluster), &[], &mut context)
            .await
            .expect("held-only edition compiles");

        assert_eq!(output.held_cluster_ids, vec![11]);
        assert!(output.published_cards.is_empty());
        assert_eq!(output.rubric_audits.len(), 1);
        assert!(output.synthesis_audits.is_empty());
        assert_eq!(output.snapshot.blocks.len(), 5);
        for block in &output.snapshot.blocks {
            assert!(block.cards.is_empty());
            assert!(block.hot_plane.story_ids.is_empty());
            assert!(block.hot_plane.s_obj.is_empty());
            assert!(block.hot_plane.sim_u8.is_empty());
        }
        LoadedEdition::from_snapshot(&output.snapshot).expect("empty snapshot valid");
        assert_eq!(
            archive.get_story_card(11).await.expect("archive lookup"),
            None
        );
        assert!(
            archive
                .recent_story_cards(None, 10)
                .await
                .expect("recent")
                .is_empty()
        );
        assert_eq!(archive.event_cluster(11), Some(held_cluster));
        let report = ledger
            .compute_weekly_report(
                1_799_999_000,
                1_800_010_000,
                &AuditDriftThresholds::default(),
            )
            .expect("empty weekly report");
        assert_eq!(report.total_cards, 0);
    }

    #[tokio::test]
    async fn snapshot_block_routing_orders_by_s_obj_and_builds_exact_sim_matrix() {
        let (sources, ownership, _geo, masker) = registries();
        let now = 1_800_003_600_i64;
        let base = now - 3_600;

        let assam_cluster = manual_cluster(
            101,
            vec![
                raw_article(
                    "assam_tribune",
                    "https://assamtribune.com/routing-flood",
                    base,
                    "Brahmaputra floodwaters inundate Guwahati relief wards in Assam",
                    "District disaster teams deployed rescue boats across Guwahati and low-lying Assam districts after continuous monsoon rainfall pushed Brahmaputra river gauges above the danger mark while relief wards opened shelters and distributed emergency supplies.",
                ),
                raw_article(
                    "rbi_press",
                    "https://rbi.org.in/routing-flood-advisory",
                    base + 30,
                    "Official flood relief advisory for Assam",
                    "District disaster teams deployed rescue boats across Guwahati and low-lying Assam districts after continuous monsoon rainfall pushed Brahmaputra river gauges above the danger mark and an advisory confirmed emergency shelter arrangements.",
                ),
            ],
            "IN-AS",
            0b100,
            vec![1.0, 0.0],
            base + 30,
        );
        let rbi_cluster = manual_cluster(
            202,
            vec![
                raw_article(
                    "rbi_press",
                    "https://rbi.org.in/routing-repo",
                    base,
                    "RBI cuts repo rate by 25 bps to 6.00%",
                    "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00 percent on Monday, lowering floating home loan EMIs and prompting commercial banks to revise fixed deposit yields across all maturities nationwide.",
                ),
                raw_article(
                    "the_hindu_national",
                    "https://thehindu.com/routing-repo",
                    base + 30,
                    "RBI repo rate cut lowers home loan EMIs",
                    "The Reserve Bank of India Monetary Policy Committee reduced the repo rate by 25 bps to 6.00 percent on Monday, lowering floating home loan EMIs for retail borrowers nationwide.",
                ),
            ],
            "IN",
            0b010,
            vec![0.707_106_77, 0.707_106_77],
            base + 30,
        );
        let unverified_cluster = manual_cluster(
            303,
            vec![
                raw_article(
                    "the_hindu_national",
                    "https://thehindu.com/routing-viral",
                    base,
                    "Viral video claims minister approved land transfer",
                    "A viral video circulating online claims a state minister approved a disputed land transfer without public records while opposition supporters shared clips and demanded an official inquiry into the recorded approval process.",
                ),
                raw_article(
                    "indian_express_india",
                    "https://indianexpress.com/routing-viral",
                    base + 30,
                    "Viral video sparks probe demands over land transfer",
                    "A viral video circulating online claims a state minister approved a disputed land transfer without public records as opposition critics circulated clips and demanded an official inquiry into the recorded approval process.",
                ),
            ],
            "IN",
            0b001,
            vec![0.0, 1.0],
            base + 30,
        );

        let archive = InMemoryArchive::new();
        let mut ledger = DriftAuditLedger::open_in_memory().expect("open audit ledger");
        let neutralizer = Neutralizer::from_json_str(NEUTRAL_JSON).expect("neutralizer");
        let llm = KeywordLlm::new();
        let embedder = HashProjectionEmbedder::default();
        let config = EditionCompileConfig {
            edition_id: 88,
            now_unix: now,
            blocks: vec![
                ZoomBlockSpec {
                    block_id: "BLR_ONLY".to_string(),
                    label: "Bengaluru".to_string(),
                    geo_mask: 0b100,
                },
                ZoomBlockSpec {
                    block_id: "AS_ONLY".to_string(),
                    label: "Assam".to_string(),
                    geo_mask: 0b010,
                },
                ZoomBlockSpec {
                    block_id: "EMPTY".to_string(),
                    label: "Empty".to_string(),
                    geo_mask: 0b1000,
                },
                ZoomBlockSpec {
                    block_id: "WORLD".to_string(),
                    label: "World".to_string(),
                    geo_mask: 0,
                },
            ],
            breaking_gate: BreakingGateConfig::default(),
            scoring_params: ScoringParams::default(),
            synthesis_config: SynthesisConfig::default(),
        };
        let mut context = EditionCompileContext {
            sources: &sources,
            ownership: &ownership,
            masker: &masker,
            neutralizer: &neutralizer,
            llm: &llm,
            embedder: &embedder,
            archive: &archive,
            audit_ledger: &mut ledger,
            config: &config,
        };
        let clusters = vec![unverified_cluster, rbi_cluster, assam_cluster];
        let output = compile_edition(&clusters, &[], &mut context)
            .await
            .expect("routing edition compiles");
        assert_eq!(output.published_cards.len(), 3);
        assert!(output.held_cluster_ids.is_empty());

        let block_ids = |block_id: &str| -> Vec<u64> {
            output
                .snapshot
                .blocks
                .iter()
                .find(|block| block.block_id == block_id)
                .unwrap_or_else(|| panic!("missing block {block_id}"))
                .cards
                .iter()
                .map(|card| card.story_id)
                .collect()
        };
        assert_eq!(block_ids("BLR_ONLY"), vec![101]);
        assert_eq!(block_ids("AS_ONLY"), vec![202]);
        assert!(block_ids("EMPTY").is_empty());
        assert_eq!(block_ids("WORLD"), vec![101, 202, 303]);

        let world = output
            .snapshot
            .blocks
            .iter()
            .find(|block| block.block_id == "WORLD")
            .expect("WORLD block");
        assert_eq!(world.hot_plane.story_ids, vec![101, 202, 303]);
        for pair in world.cards.windows(2) {
            assert!(pair[0].s_obj >= pair[1].s_obj);
        }
        assert!(world.cards[0].s_obj > world.cards[1].s_obj);
        assert!(world.cards[1].s_obj > world.cards[2].s_obj);
        assert!(world.cards[2].rumor_capped);
        assert!((world.cards[2].s_obj - 4.5).abs() < 1e-6);

        let expected_sim = pairwise_sim_u8(&[
            &[1.0_f32, 0.0],
            &[0.707_106_77_f32, 0.707_106_77],
            &[0.0_f32, 1.0],
        ]);
        assert_eq!(world.hot_plane.sim_u8, expected_sim);
        let n = 3usize;
        assert_eq!(world.hot_plane.sim_u8.len(), n * n);
        for i in 0..n {
            assert_eq!(world.hot_plane.sim_u8[i * n + i], 255);
            for j in 0..n {
                assert_eq!(
                    world.hot_plane.sim_u8[i * n + j],
                    world.hot_plane.sim_u8[j * n + i]
                );
            }
        }
        assert_eq!(world.hot_plane.emergency_flag, vec![1, 0, 0]);
        assert_eq!(
            world.hot_plane.s_obj,
            world
                .cards
                .iter()
                .map(|card| card.s_obj)
                .collect::<Vec<_>>()
        );
        assert!(world.cards[0].under_reported_boosted);
        assert!(world.cards[0].emergency_eligible);
        assert_eq!(world.cards[1].verification_tier, 0);
        assert_eq!(world.cards[2].verification_tier, 2);
        LoadedEdition::from_snapshot(&output.snapshot).expect("routing snapshot valid");
    }

    #[test]
    fn edition_error_display_covers_every_variant() {
        let snapshot_err = SnapshotError::InvalidFormat("bad".to_string());
        let err = EditionError::from(snapshot_err.clone());
        assert_eq!(err, EditionError::Snapshot(snapshot_err));
        assert!(err.to_string().contains("snapshot"));
        let audit_err = AuditError::Query("no row".to_string());
        let err = EditionError::from(audit_err.clone());
        assert_eq!(err, EditionError::Audit(audit_err));
        assert!(err.to_string().contains("audit"));
        let archive_err = ArchiveError::Database("down".to_string());
        let err = EditionError::from(archive_err.clone());
        assert_eq!(err, EditionError::Archive(archive_err));
        assert!(err.to_string().contains("archive"));
        let synth_err = SynthesizeError::EmptyCluster;
        let err = EditionError::from(synth_err.clone());
        assert_eq!(err, EditionError::Synthesize(synth_err));
        assert!(err.to_string().contains("synthesis"));
        let pipeline_err = PipelineError::Embed(crate::embed::EmbedError::InvalidConfig(
            "bad dims".to_string(),
        ));
        let err = EditionError::from(pipeline_err.clone());
        assert_eq!(err, EditionError::Pipeline(pipeline_err));
        assert!(err.to_string().contains("pipeline"));
    }
}
