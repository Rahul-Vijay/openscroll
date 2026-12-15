//! Milestone 1 Lane 4: Lock-free `ArcSwap` edition serving + `axum` Glass-Box HTTP API.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arc_swap::{ArcSwap, Guard};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use openscroll_core::contracts::FRAMING_DIVERGENCE_THRESHOLD;
use openscroll_core::ranking::{
    MAX_BLOCK_STORIES, MAX_SOURCE_NUDGES, MAX_TOPICS, UserProfileBin,
};
use openscroll_core::registry::{OwnershipGraph, ParentGroupInfo, SourceEntry, SourceRegistry};
use openscroll_core::snapshot::{
    ArchivedCardSnapshot, ArchivedZoomBlockSnapshot, LoadedEdition, SnapshotError, WhyRankedTrace,
    build_why_ranked_trace, rank_archived_block, verification_tier_from_u8,
};
use serde::{Deserialize, Serialize};
use tower_http::compression::CompressionLayer;

use crate::profile_store::{InMemoryProfileStore, UserProfileStore};

pub const DEFAULT_FEED_LIMIT: usize = 15;
pub const MAX_FEED_LIMIT: usize = 50;
pub const DEFAULT_MMR_LAMBDA: f32 = 0.72;

const EMBEDDED_SOURCES_YAML: &str = include_str!("../../../registries/sources.yaml");
const EMBEDDED_OWNERSHIP_JSON: &str = include_str!("../../../registries/ownership_graph.json");

#[derive(Debug, Clone, Serialize)]
pub struct SourcesResponse {
    pub version: u32,
    pub source_count: usize,
    pub sources: Vec<SourceEntry>,
    pub parent_groups: BTreeMap<String, ParentGroupInfo>,
}

fn load_sources_response() -> SourcesResponse {
    let registry = SourceRegistry::from_yaml_str(EMBEDDED_SOURCES_YAML)
        .expect("embedded registries/sources.yaml must be valid");
    let ownership = OwnershipGraph::from_json_str(EMBEDDED_OWNERSHIP_JSON)
        .expect("embedded registries/ownership_graph.json must be valid");
    ownership
        .validate_sources(&registry)
        .expect("embedded source and ownership registries must agree");
    SourcesResponse {
        version: registry.version(),
        source_count: registry.sources().len(),
        sources: registry.sources().to_vec(),
        parent_groups: ownership.parent_groups,
    }
}

#[derive(Clone)]
pub struct AppState {
    edition: Arc<ArcSwap<LoadedEdition>>,
    snapshot_path: Option<PathBuf>,
    profiles: Arc<dyn UserProfileStore>,
    sources: Arc<SourcesResponse>,
}

impl AppState {
    pub fn new(edition: LoadedEdition, snapshot_path: Option<PathBuf>) -> Self {
        Self::with_profile_store(
            edition,
            snapshot_path,
            Arc::new(InMemoryProfileStore::new()),
        )
    }

    pub fn with_profile_store(
        edition: LoadedEdition,
        snapshot_path: Option<PathBuf>,
        profiles: Arc<dyn UserProfileStore>,
    ) -> Self {
        Self {
            edition: Arc::new(ArcSwap::from_pointee(edition)),
            snapshot_path,
            profiles,
            sources: Arc::new(load_sources_response()),
        }
    }

    /// Wait-free guard without touching the `Arc` atomic refcount on hot read paths.
    #[inline]
    pub fn load_guard(&self) -> Guard<Arc<LoadedEdition>> {
        self.edition.load()
    }

    pub fn current(&self) -> Arc<LoadedEdition> {
        self.edition.load_full()
    }

    /// Lock-free pointer swap of a pre-validated edition.
    pub fn reload_edition(&self, edition: LoadedEdition) {
        self.edition.store(Arc::new(edition));
    }

    /// Validate a file completely before swapping; corrupt files keep the previous edition live.
    pub fn reload_from_path(&self, path: &Path) -> Result<u64, SnapshotError> {
        let loaded = LoadedEdition::from_file(path)?;
        let edition_id: u64 = loaded.archived().edition_id.into();
        self.reload_edition(loaded);
        Ok(edition_id)
    }

    pub fn snapshot_path(&self) -> Option<&Path> {
        self.snapshot_path.as_deref()
    }
}

#[derive(Debug, Deserialize)]
pub struct FeedQuery {
    pub user_id: Option<u64>,
    pub geo_mask: Option<u64>,
    pub block: Option<String>,
    pub limit: Option<usize>,
    pub include_trace: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub edition_id: u64,
    pub generated_at_unix: i64,
    pub block_count: usize,
}

#[derive(Debug, Deserialize)]
pub struct FeedbackRequest {
    pub user_id: u64,
    pub topic_idx: Option<usize>,
    pub topic_delta_q100: Option<i16>,
    pub essential: Option<bool>,
    pub source_slot: Option<usize>,
    pub source_delta_q100: Option<i16>,
    pub zoom_masks: Option<[u64; 5]>,
}

fn serialize_topic_mults<S>(
    mults: &[u8; MAX_TOPICS],
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    use serde::ser::SerializeTuple;
    let mut tuple = serializer.serialize_tuple(MAX_TOPICS)?;
    for &mult in mults {
        tuple.serialize_element(&mult)?;
    }
    tuple.end()
}

#[derive(Debug, Serialize)]
pub struct FeedbackResponse {
    pub user_id: u64,
    #[serde(serialize_with = "serialize_topic_mults")]
    pub topic_mults_q100: [u8; MAX_TOPICS],
    pub source_nudges_q100: [i8; MAX_SOURCE_NUDGES],
    pub zoom_masks: [u64; 5],
    /// Always 0: feedback stays strictly inside this user's private profile (∇_global = 0).
    pub global_gradient: u8,
}

#[derive(Debug, Serialize)]
pub struct FeedResponse {
    pub edition_id: u64,
    pub generated_at_unix: i64,
    pub user_id: Option<u64>,
    pub geo_mask: u64,
    pub block: Option<String>,
    pub limit: usize,
    pub include_trace: bool,
    pub blocks: Vec<BlockResponse>,
}

#[derive(Debug, Serialize)]
pub struct BlockResponse {
    pub block_id: String,
    pub label: String,
    pub geo_mask: u64,
    pub cards: Vec<CardResponse>,
}

#[derive(Debug, Serialize)]
pub struct CardResponse {
    pub story_id: u64,
    pub headline_neutral: String,
    pub summary_60w: String,
    pub word_count: u16,
    pub verification_tier: &'static str,
    pub evidence_gap: Option<String>,
    pub d_frame: f32,
    pub livelihood: f32,
    pub evidence: f32,
    pub breadth_norm: f32,
    pub s_obj: f32,
    pub freshness: f32,
    pub rumor_capped: bool,
    pub under_reported_boosted: bool,
    pub emergency_eligible: bool,
    pub parent_group_count: u16,
    pub wire_collapsed_count: u16,
    pub primary_region: String,
    pub sources: Vec<SourceResponse>,
    pub framing_perspectives: Vec<FramingResponse>,
    pub published_at_unix: i64,
    pub updated_at_unix: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why_ranked: Option<WhyRankedTrace>,
}

#[derive(Debug, Serialize)]
pub struct SourceResponse {
    pub source_id: String,
    pub source_name: String,
    pub parent_group: String,
    pub url: String,
}

#[derive(Debug, Serialize)]
pub struct FramingResponse {
    pub outlet_name: String,
    pub focus_summary: String,
    pub source_url: String,
}

#[derive(Debug, Serialize)]
struct ReloadResponse {
    status: &'static str,
    edition_id: u64,
}

#[derive(Debug, Serialize)]
struct ErrorResponse {
    status: &'static str,
    error: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    retained_edition_id: Option<u64>,
}

fn tier_label(value: u8) -> &'static str {
    match verification_tier_from_u8(value) {
        Some(openscroll_core::scoring::VerificationTier::Verified) => "Verified",
        Some(openscroll_core::scoring::VerificationTier::Developing) => "Developing",
        Some(openscroll_core::scoring::VerificationTier::UnverifiedClaim) => "UnverifiedClaim",
        None => "Developing",
    }
}

fn build_card_response(
    card: &ArchivedCardSnapshot,
    why_ranked: Option<WhyRankedTrace>,
) -> CardResponse {
    let d_frame: f32 = card.d_frame.into();
    let framing_perspectives = if d_frame >= FRAMING_DIVERGENCE_THRESHOLD {
        card.framing_perspectives
            .iter()
            .map(|p| FramingResponse {
                outlet_name: p.outlet_name.as_str().to_string(),
                focus_summary: p.focus_summary.as_str().to_string(),
                source_url: p.source_url.as_str().to_string(),
            })
            .collect()
    } else {
        Vec::new()
    };
    let sources = card
        .sources
        .iter()
        .map(|s| SourceResponse {
            source_id: s.source_id.as_str().to_string(),
            source_name: s.source_name.as_str().to_string(),
            parent_group: s.parent_group.as_str().to_string(),
            url: s.url.as_str().to_string(),
        })
        .collect();

    CardResponse {
        story_id: card.story_id.into(),
        headline_neutral: card.headline_neutral.as_str().to_string(),
        summary_60w: card.summary_60w.as_str().to_string(),
        word_count: card.word_count.into(),
        verification_tier: tier_label(card.verification_tier),
        evidence_gap: card
            .evidence_gap
            .as_ref()
            .map(|gap| gap.as_str().to_string()),
        d_frame,
        livelihood: card.livelihood.into(),
        evidence: card.evidence.into(),
        breadth_norm: card.breadth_norm.into(),
        s_obj: card.s_obj.into(),
        freshness: card.freshness.into(),
        rumor_capped: card.rumor_capped,
        under_reported_boosted: card.under_reported_boosted,
        emergency_eligible: card.emergency_eligible,
        parent_group_count: card.parent_group_count.into(),
        wire_collapsed_count: card.wire_collapsed_count.into(),
        primary_region: card.primary_region.as_str().to_string(),
        sources,
        framing_perspectives,
        published_at_unix: card.published_at_unix.into(),
        updated_at_unix: card.updated_at_unix.into(),
        why_ranked,
    }
}

fn rank_block_response(
    block: &ArchivedZoomBlockSnapshot,
    user: &UserProfileBin,
    geo_mask: u64,
    limit: usize,
    include_trace: bool,
) -> BlockResponse {
    let base_role_fit = [7.5f32; MAX_TOPICS];
    let mut slots = Vec::with_capacity(limit.min(MAX_BLOCK_STORIES));
    rank_archived_block(
        block,
        user,
        geo_mask,
        &base_role_fit,
        DEFAULT_MMR_LAMBDA,
        limit,
        &mut slots,
    );
    let mut cards = Vec::with_capacity(slots.len());
    for (i, slot) in slots.iter().enumerate() {
        let Some(archived_card) = block.cards.get(slot.index) else {
            continue;
        };
        let trace = include_trace.then(|| build_why_ranked_trace(i + 1, slot, archived_card));
        cards.push(build_card_response(archived_card, trace));
    }
    BlockResponse {
        block_id: block.block_id.as_str().to_string(),
        label: block.label.as_str().to_string(),
        geo_mask: block.geo_mask.into(),
        cards,
    }
}

async fn healthz(State(state): State<AppState>) -> Json<HealthResponse> {
    let loaded = state.load_guard();
    let archived = loaded.archived();
    Json(HealthResponse {
        status: "ok",
        edition_id: archived.edition_id.into(),
        generated_at_unix: archived.generated_at_unix.into(),
        block_count: archived.blocks.len(),
    })
}

async fn get_sources(State(state): State<AppState>) -> Json<SourcesResponse> {
    Json(state.sources.as_ref().clone())
}

async fn get_feed(
    State(state): State<AppState>,
    Query(query): Query<FeedQuery>,
) -> Response {
    let limit = query
        .limit
        .unwrap_or(DEFAULT_FEED_LIMIT)
        .clamp(1, MAX_FEED_LIMIT);
    let include_trace = query.include_trace.unwrap_or(true);
    let user = match query.user_id {
        Some(user_id) => match state.profiles.get(user_id) {
            Ok(Some(mut profile)) => {
                profile.user_id = user_id;
                profile
            }
            Ok(None) => UserProfileBin {
                user_id,
                ..UserProfileBin::default()
            },
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        status: "error",
                        error: err.to_string(),
                        retained_edition_id: None,
                    }),
                )
                    .into_response();
            }
        },
        None => UserProfileBin::default(),
    };
    let geo_mask = query.geo_mask.unwrap_or_else(|| {
        user.zoom_masks
            .iter()
            .copied()
            .fold(0u64, |acc, m| acc | m)
    });

    let loaded = state.load_guard();
    let archived = loaded.archived();
    let mut blocks = Vec::new();
    for block in archived.blocks.iter() {
        if let Some(filter) = query.block.as_deref()
            && block.block_id.as_str() != filter
        {
            continue;
        }
        blocks.push(rank_block_response(
            block,
            &user,
            geo_mask,
            limit,
            include_trace,
        ));
    }

    Json(FeedResponse {
        edition_id: archived.edition_id.into(),
        generated_at_unix: archived.generated_at_unix.into(),
        user_id: query.user_id,
        geo_mask,
        block: query.block,
        limit,
        include_trace,
        blocks,
    })
    .into_response()
}

async fn post_profile_feedback(
    State(state): State<AppState>,
    Json(request): Json<FeedbackRequest>,
) -> Response {
    if let Some(topic_idx) = request.topic_idx
        && topic_idx >= MAX_TOPICS
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                status: "error",
                error: format!(
                    "topic_idx {topic_idx} out of range (must be < {MAX_TOPICS})"
                ),
                retained_edition_id: None,
            }),
        )
            .into_response();
    }
    if let Some(source_slot) = request.source_slot
        && source_slot >= MAX_SOURCE_NUDGES
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                status: "error",
                error: format!(
                    "source_slot {source_slot} out of range (must be < {MAX_SOURCE_NUDGES})"
                ),
                retained_edition_id: None,
            }),
        )
            .into_response();
    }

    if request.topic_idx.is_some() != request.topic_delta_q100.is_some() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                status: "error",
                error: "topic_idx and topic_delta_q100 must be provided together".to_string(),
                retained_edition_id: None,
            }),
        )
            .into_response();
    }
    if request.source_slot.is_some() != request.source_delta_q100.is_some() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                status: "error",
                error: "source_slot and source_delta_q100 must be provided together".to_string(),
                retained_edition_id: None,
            }),
        )
            .into_response();
    }

    let FeedbackRequest {
        user_id,
        topic_idx,
        topic_delta_q100,
        essential,
        source_slot,
        source_delta_q100,
        zoom_masks,
    } = request;
    let profiles = Arc::clone(&state.profiles);
    let result = tokio::task::spawn_blocking(move || {
        let mut mutate = |profile: &mut UserProfileBin| {
            if let Some(masks) = zoom_masks {
                profile.zoom_masks = masks;
            }
            if let (Some(idx), Some(delta)) = (topic_idx, topic_delta_q100) {
                profile.apply_private_feedback(idx, delta, essential.unwrap_or(true));
            }
            if let (Some(slot), Some(delta)) = (source_slot, source_delta_q100) {
                profile.apply_source_nudge(slot, delta);
            }
        };
        profiles.update_or_create(user_id, &mut mutate)
    })
    .await;

    match result {
        Ok(Ok(profile)) => (
            StatusCode::OK,
            Json(FeedbackResponse {
                user_id,
                topic_mults_q100: profile.topic_mults_q100,
                source_nudges_q100: profile.source_nudges_q100,
                zoom_masks: profile.zoom_masks,
                global_gradient: 0,
            }),
        )
            .into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                status: "error",
                error: err.to_string(),
                retained_edition_id: None,
            }),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                status: "error",
                error: format!("profile feedback task failed: {join_err}"),
                retained_edition_id: None,
            }),
        )
            .into_response(),
    }
}

async fn admin_reload(State(state): State<AppState>) -> Response {
    let Some(path) = state.snapshot_path().map(Path::to_path_buf) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                status: "error",
                error: "no snapshot_path configured for this server".to_string(),
                retained_edition_id: None,
            }),
        )
            .into_response();
    };
    let reload_state = state.clone();
    let result = tokio::task::spawn_blocking(move || reload_state.reload_from_path(&path)).await;
    match result {
        Ok(Ok(edition_id)) => (
            StatusCode::OK,
            Json(ReloadResponse {
                status: "reloaded",
                edition_id,
            }),
        )
            .into_response(),
        Ok(Err(err)) => {
            let retained = state.load_guard();
            let retained_edition_id: u64 = retained.archived().edition_id.into();
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    status: "error",
                    error: err.to_string(),
                    retained_edition_id: Some(retained_edition_id),
                }),
            )
                .into_response()
        }
        Err(join_err) => {
            let retained = state.load_guard();
            let retained_edition_id: u64 = retained.archived().edition_id.into();
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    status: "error",
                    error: format!("reload task failed: {join_err}"),
                    retained_edition_id: Some(retained_edition_id),
                }),
            )
                .into_response()
        }
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/feed", get(get_feed))
        .route("/v1/sources", get(get_sources))
        .route("/v1/profile/feedback", post(post_profile_feedback))
        .route("/v1/admin/reload", post(admin_reload))
        .layer(CompressionLayer::new())
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use openscroll_core::snapshot::EditionSnapshot;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tower::ServiceExt;

    use crate::demo::build_demo_edition;

    fn demo_state(snapshot_path: Option<PathBuf>) -> AppState {
        let snapshot = build_demo_edition();
        let loaded = LoadedEdition::from_snapshot(&snapshot).expect("demo snapshot valid");
        AppState::new(loaded, snapshot_path)
    }

    async fn json_body(response: Response) -> serde_json::Value {
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        serde_json::from_slice(&bytes).expect("json body")
    }

    fn get_request(uri: &str) -> Request<Body> {
        Request::builder()
            .uri(uri)
            .body(Body::empty())
            .expect("request")
    }

    fn post_request(uri: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .body(Body::empty())
            .expect("request")
    }

    fn temp_snapshot_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "openscroll-serve-{tag}-{}-{nanos}.rkyv",
            std::process::id()
        ))
    }

    fn card_by_id(block: &serde_json::Value, story_id: u64) -> Option<&serde_json::Value> {
        block["cards"]
            .as_array()?
            .iter()
            .find(|card| card["story_id"].as_u64() == Some(story_id))
    }

    #[tokio::test]
    async fn healthz_returns_expected_edition_metadata() {
        let router = build_router(demo_state(None));
        let response = router
            .oneshot(get_request("/healthz"))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["status"], "ok");
        assert_eq!(body["edition_id"], 1);
        assert_eq!(body["block_count"], 3);
        assert!(body["generated_at_unix"].as_i64().is_some());
    }

    #[tokio::test]
    async fn feed_returns_ranked_blocks_traces_and_invariants() {
        let router = build_router(demo_state(None));
        let response = router
            .oneshot(get_request("/v1/feed?geo_mask=1&limit=15"))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["edition_id"], 1);
        assert_eq!(body["limit"], 15);
        let blocks = body["blocks"].as_array().expect("blocks array");
        assert_eq!(blocks.len(), 3);

        // Emergency pin at #1 in the matching Bengaluru block.
        let blr = blocks
            .iter()
            .find(|b| b["block_id"] == "IN-KA-BLR")
            .expect("blr block");
        let top = &blr["cards"][0];
        assert_eq!(top["story_id"], 1001);
        let trace = &top["why_ranked"];
        assert_eq!(trace["rank"], 1);
        assert_eq!(trace["pinned_emergency"], true);
        assert!(
            trace["explanation"]
                .as_str()
                .expect("explanation")
                .contains("Emergency pin")
        );
        assert!(
            (trace["obj_contribution"].as_f64().expect("num")
                - 0.45 * trace["s_obj"].as_f64().expect("num"))
            .abs()
                < 1e-4
        );
        // Low d_frame card must not expose framing perspectives even if present in snapshot.
        if let Some(metro) = card_by_id(blr, 1002) {
            assert_eq!(metro["framing_perspectives"].as_array().unwrap().len(), 0);
        }

        // India block: RBI framing perspectives included (d_frame >= 0.28, neutral labels only).
        let india = blocks
            .iter()
            .find(|b| b["block_id"] == "IN")
            .expect("india block");
        let rbi = card_by_id(india, 2001).expect("rbi card");
        let perspectives = rbi["framing_perspectives"].as_array().expect("perspectives");
        assert_eq!(perspectives.len(), 3);
        for p in perspectives {
            let obj = p.as_object().expect("perspective object");
            assert!(obj.contains_key("outlet_name"));
            assert!(obj.contains_key("focus_summary"));
            assert!(obj.contains_key("source_url"));
            assert!(!obj.contains_key("left"));
            assert!(!obj.contains_key("right"));
        }

        // Controversy cap excludes duplicate story 2003 while keeping primary 2002.
        assert!(card_by_id(india, 2002).is_some());
        assert!(card_by_id(india, 2003).is_none());

        // Rumor-capped card carries UnverifiedClaim + explicit evidence_gap + trace flag.
        let rumor = card_by_id(india, 2004).expect("rumor card");
        assert_eq!(rumor["verification_tier"], "UnverifiedClaim");
        assert!(rumor["evidence_gap"].as_str().is_some());
        assert!(rumor["s_obj"].as_f64().expect("s_obj") <= 4.5);
        let rumor_trace = &rumor["why_ranked"];
        assert_eq!(rumor_trace["rumor_capped"], true);
        assert!(
            rumor_trace["explanation"]
                .as_str()
                .expect("explanation")
                .contains("Rumor cap")
        );

        // Without geo_mask match, emergency is not pinned and metro outranks it.
        let router = build_router(demo_state(None));
        let response = router
            .oneshot(get_request("/v1/feed?geo_mask=0&block=IN-KA-BLR"))
            .await
            .expect("response");
        let body = json_body(response).await;
        let blr = &body["blocks"][0];
        assert_eq!(blr["cards"][0]["story_id"], 1002);
        assert_eq!(blr["cards"][0]["why_ranked"]["pinned_emergency"], false);
    }

    #[tokio::test]
    async fn feed_block_filter_trace_toggle_and_limit_clamp() {
        let router = build_router(demo_state(None));
        let response = router
            .clone()
            .oneshot(get_request("/v1/feed?block=IN"))
            .await
            .expect("response");
        let body = json_body(response).await;
        let blocks = body["blocks"].as_array().expect("blocks");
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["block_id"], "IN");
        assert_eq!(blocks[0]["cards"].as_array().expect("cards").len(), 4);

        let response = router
            .clone()
            .oneshot(get_request("/v1/feed?block=IN&include_trace=false"))
            .await
            .expect("response");
        let body = json_body(response).await;
        for card in body["blocks"][0]["cards"].as_array().expect("cards") {
            assert!(card.get("why_ranked").is_none());
        }

        let response = router
            .oneshot(get_request("/v1/feed?block=IN&limit=0"))
            .await
            .expect("response");
        let body = json_body(response).await;
        assert_eq!(body["limit"], 1);
        assert_eq!(body["blocks"][0]["cards"].as_array().expect("cards").len(), 1);
    }

    #[tokio::test]
    async fn admin_reload_hot_swaps_live_and_retains_edition_on_corrupt_file() {
        let path = temp_snapshot_path("hot-reload");
        let edition1: EditionSnapshot = build_demo_edition();
        edition1.write_atomic(&path).expect("write edition 1");
        let state = demo_state(Some(path.clone()));
        let router = build_router(state);

        let body = json_body(
            router
                .clone()
                .oneshot(get_request("/healthz"))
                .await
                .expect("healthz"),
        )
        .await;
        assert_eq!(body["edition_id"], 1);

        let mut edition2 = build_demo_edition();
        edition2.edition_id = 2;
        edition2.generated_at_unix += 60;
        edition2.write_atomic(&path).expect("write edition 2");

        let response = router
            .clone()
            .oneshot(post_request("/v1/admin/reload"))
            .await
            .expect("reload");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["status"], "reloaded");
        assert_eq!(body["edition_id"], 2);

        let body = json_body(
            router
                .clone()
                .oneshot(get_request("/v1/feed"))
                .await
                .expect("feed"),
        )
        .await;
        assert_eq!(body["edition_id"], 2);

        std::fs::write(&path, b"corrupt snapshot bytes").expect("corrupt write");
        let response = router
            .clone()
            .oneshot(post_request("/v1/admin/reload"))
            .await
            .expect("reload corrupt");
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = json_body(response).await;
        assert_eq!(body["status"], "error");
        assert_eq!(body["retained_edition_id"], 2);

        let body = json_body(
            router
                .oneshot(get_request("/v1/feed"))
                .await
                .expect("feed after corrupt"),
        )
        .await;
        assert_eq!(body["edition_id"], 2);
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn admin_reload_without_snapshot_path_returns_bad_request() {
        let router = build_router(demo_state(None));
        let response = router
            .oneshot(post_request("/v1/admin/reload"))
            .await
            .expect("reload");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await;
        assert_eq!(body["status"], "error");
    }

    fn temp_profile_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "openscroll-serve-profile-{tag}-{}-{nanos}",
            std::process::id()
        ))
    }

    fn post_json_request(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .expect("json request")
    }

    async fn feed_body(router: &Router, uri: &str) -> serde_json::Value {
        let response = router
            .clone()
            .oneshot(get_request(uri))
            .await
            .expect("feed response");
        assert_eq!(response.status(), StatusCode::OK);
        json_body(response).await
    }

    #[tokio::test]
    async fn feedback_mutates_only_that_users_private_profile_and_feed() {
        use crate::profile_store::{LmdbProfileConfig, LmdbProfileStore, UserProfileStore};

        let dir = temp_profile_dir("feedback-isolation");
        let store = Arc::new(
            LmdbProfileStore::open(
                &dir,
                LmdbProfileConfig {
                    map_size_bytes: 4 * 1024 * 1024,
                    max_readers: 64,
                },
            )
            .expect("open lmdb store"),
        );
        let snapshot = build_demo_edition();
        let loaded = LoadedEdition::from_snapshot(&snapshot).expect("demo snapshot valid");
        let state = AppState::with_profile_store(loaded, None, Arc::clone(&store) as Arc<dyn UserProfileStore>);
        let router = build_router(state);

        let user_b_before = feed_body(&router, "/v1/feed?user_id=2&block=IN").await;
        let user_a_before = feed_body(&router, "/v1/feed?user_id=1&block=IN").await;
        assert_eq!(
            card_by_id(&user_a_before["blocks"][0], 2001).expect("rbi card")["why_ranked"]
                ["topic_mult"],
            1.0
        );

        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 1,
                    "topic_idx": 1,
                    "topic_delta_q100": 50,
                    "essential": true,
                    "source_slot": 3,
                    "source_delta_q100": 125,
                    "zoom_masks": [11, 22, 33, 44, 55]
                }),
            ))
            .await
            .expect("feedback response");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["user_id"], 1);
        assert_eq!(body["topic_mults_q100"][1], 150);
        assert_eq!(body["source_nudges_q100"][3], 80);
        assert_eq!(body["zoom_masks"], serde_json::json!([11, 22, 33, 44, 55]));
        assert_eq!(body["global_gradient"], 0);

        let user_a_after = feed_body(&router, "/v1/feed?user_id=1&block=IN").await;
        assert_eq!(
            card_by_id(&user_a_after["blocks"][0], 2001).expect("rbi card")["why_ranked"]
                ["topic_mult"],
            1.5
        );
        // User B's feed is bit-for-bit unchanged: ∇_global = 0.
        let user_b_after = feed_body(&router, "/v1/feed?user_id=2&block=IN").await;
        assert_eq!(user_b_after["blocks"], user_b_before["blocks"]);
        assert_eq!(
            card_by_id(&user_b_after["blocks"][0], 2001).expect("rbi card")["why_ranked"]
                ["topic_mult"],
            1.0
        );
        assert_eq!(store.get(2).expect("user b lookup"), None);
        let stored_a = store.get(1).expect("user a lookup").expect("user a saved");
        assert_eq!(stored_a.topic_mults_q100[1], 150);
        assert_eq!(stored_a.zoom_masks, [11, 22, 33, 44, 55]);

        // Essential topic clamped at [30, 180]; non-essential clamped at [0, 180].
        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 1,
                    "topic_idx": 1,
                    "topic_delta_q100": -500,
                    "essential": true
                }),
            ))
            .await
            .expect("essential clamp");
        let body = json_body(response).await;
        assert_eq!(body["topic_mults_q100"][1], 30);
        assert_eq!(body["source_nudges_q100"][3], 80);

        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 1,
                    "topic_idx": 4,
                    "topic_delta_q100": -500,
                    "essential": false,
                    "source_slot": 11,
                    "source_delta_q100": -500
                }),
            ))
            .await
            .expect("non-essential clamp");
        let body = json_body(response).await;
        assert_eq!(body["topic_mults_q100"][4], 0);
        assert_eq!(body["source_nudges_q100"][11], -80);

        let user_a_bottom = feed_body(&router, "/v1/feed?user_id=1&block=IN").await;
        assert_eq!(
            card_by_id(&user_a_bottom["blocks"][0], 2001).expect("rbi card")["why_ranked"]
                ["topic_mult"],
            0.3
        );
        let user_b_final = feed_body(&router, "/v1/feed?user_id=2&block=IN").await;
        assert_eq!(user_b_final["blocks"], user_b_before["blocks"]);

        drop(router);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn feedback_rejects_out_of_range_topic_and_source_slots() {
        let router = build_router(demo_state(None));

        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 9,
                    "topic_idx": MAX_TOPICS,
                    "topic_delta_q100": 10,
                    "essential": true
                }),
            ))
            .await
            .expect("bad topic");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await;
        assert_eq!(body["status"], "error");

        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 9,
                    "source_slot": MAX_SOURCE_NUDGES,
                    "source_delta_q100": 10
                }),
            ))
            .await
            .expect("bad source");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        let response = router
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 9,
                    "topic_idx": MAX_TOPICS - 1,
                    "topic_delta_q100": 10,
                    "essential": true,
                    "source_slot": MAX_SOURCE_NUDGES - 1,
                    "source_delta_q100": 10
                }),
            ))
            .await
            .expect("boundary valid");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["topic_mults_q100"][MAX_TOPICS - 1], 110);
        assert_eq!(body["source_nudges_q100"][MAX_SOURCE_NUDGES - 1], 10);
        assert_eq!(body["global_gradient"], 0);
    }

    #[tokio::test]
    async fn feedback_handles_i16_extremes_and_defaults_essential_true() {
        let router = build_router(demo_state(None));

        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 21,
                    "topic_idx": 0,
                    "topic_delta_q100": i16::MAX,
                    "essential": true,
                    "source_slot": 0,
                    "source_delta_q100": i16::MAX
                }),
            ))
            .await
            .expect("max extreme");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["topic_mults_q100"][0], 180);
        assert_eq!(body["source_nudges_q100"][0], 80);

        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 21,
                    "topic_idx": 0,
                    "topic_delta_q100": i16::MIN,
                    "essential": true,
                    "source_slot": 0,
                    "source_delta_q100": i16::MIN
                }),
            ))
            .await
            .expect("min extreme");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["topic_mults_q100"][0], 30);
        assert_eq!(body["source_nudges_q100"][0], -80);

        // Omitting "essential" must default to true (clamp at 30, never 0).
        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 22,
                    "topic_idx": 3,
                    "topic_delta_q100": -500
                }),
            ))
            .await
            .expect("omitted essential");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["topic_mults_q100"][3], 30);

        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 22,
                    "topic_idx": 3,
                    "topic_delta_q100": i16::MAX
                }),
            ))
            .await
            .expect("omitted essential max");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["topic_mults_q100"][3], 180);

        // Explicit essential: false still allows muting to 0.
        let response = router
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 22,
                    "topic_idx": 3,
                    "topic_delta_q100": -500,
                    "essential": false
                }),
            ))
            .await
            .expect("explicit non-essential");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["topic_mults_q100"][3], 0);
    }

    #[tokio::test]
    async fn feedback_rejects_half_specified_pairs_without_storing_profile() {
        let state = demo_state(None);
        let profiles = Arc::clone(&state.profiles);
        let router = build_router(state);

        let invalid_bodies = [
            serde_json::json!({"user_id": 31, "topic_idx": 2}),
            serde_json::json!({"user_id": 31, "topic_delta_q100": 25}),
            serde_json::json!({"user_id": 31, "source_slot": 4}),
            serde_json::json!({"user_id": 31, "source_delta_q100": 25}),
        ];
        for payload in invalid_bodies {
            let response = router
                .clone()
                .oneshot(post_json_request("/v1/profile/feedback", payload))
                .await
                .expect("half-specified response");
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let body = json_body(response).await;
            assert_eq!(body["status"], "error");
            assert!(profiles.get(31).expect("profile lookup").is_none());
        }
    }

    #[tokio::test]
    async fn persisted_zoom_masks_default_feed_geo_mask_and_pin_emergency() {
        let router = build_router(demo_state(None));

        let response = router
            .clone()
            .oneshot(post_json_request(
                "/v1/profile/feedback",
                serde_json::json!({
                    "user_id": 41,
                    "zoom_masks": [1, 0, 0, 0, 0]
                }),
            ))
            .await
            .expect("persist zoom masks");
        assert_eq!(response.status(), StatusCode::OK);

        let body = feed_body(&router, "/v1/feed?user_id=41&block=IN-KA-BLR").await;
        assert_eq!(body["geo_mask"], 1);
        let blr = &body["blocks"][0];
        let top = &blr["cards"][0];
        assert_eq!(top["story_id"], 1001);
        assert_eq!(top["why_ranked"]["pinned_emergency"], true);

        // Explicit geo_mask still overrides persisted zoom_masks.
        let body = feed_body(&router, "/v1/feed?user_id=41&block=IN-KA-BLR&geo_mask=0").await;
        assert_eq!(body["geo_mask"], 0);
        let top = &body["blocks"][0]["cards"][0];
        assert_eq!(top["story_id"], 1002);
        assert_eq!(top["why_ranked"]["pinned_emergency"], false);

        // Anonymous/default users still yield geo_mask 0.
        let body = feed_body(&router, "/v1/feed?block=IN-KA-BLR").await;
        assert_eq!(body["geo_mask"], 0);
    }

    #[tokio::test]
    async fn sources_endpoint_publishes_vetted_outlets_and_ownership_metadata() {
        let router = build_router(demo_state(None));
        let response = router
            .oneshot(get_request("/v1/sources"))
            .await
            .expect("sources response");
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["version"], 1);
        assert_eq!(body["source_count"], 10);
        let sources = body["sources"].as_array().expect("sources array");
        assert_eq!(sources.len(), 10);

        let rbi = sources
            .iter()
            .find(|source| source["id"] == "rbi_press")
            .expect("RBI source present");
        assert_eq!(rbi["parent_group"], "official_rbi");
        assert_eq!(rbi["outlet_type"], "official_primary");
        assert_eq!(rbi["region_id"], "IN");
        assert_eq!(rbi["lang"], "en");
        assert!(
            rbi["rss_url"]
                .as_str()
                .expect("rss url")
                .starts_with("https://")
        );

        let hindu_blr = sources
            .iter()
            .find(|source| source["id"] == "the_hindu_blr")
            .expect("The Hindu Bengaluru present");
        assert_eq!(hindu_blr["parent_group"], "grp_hindu");
        assert_eq!(hindu_blr["outlet_type"], "regional_local");
        assert_eq!(hindu_blr["region_id"], "IN-KA-BLR");

        let parent_groups = body["parent_groups"].as_object().expect("parent groups object");
        assert_eq!(parent_groups.len(), 9);
        assert_eq!(parent_groups["grp_hindu"]["camp_cluster"], "broadsheet_a");
        assert_eq!(parent_groups["grp_hindu"]["independent_org"], true);
        assert_eq!(parent_groups["official_rbi"]["camp_cluster"], "institutional");
    }

    #[tokio::test]
    async fn feed_compresses_with_zstd_and_gzip_accept_encoding() {
        use axum::http::header::{ACCEPT_ENCODING, CONTENT_ENCODING};

        for (encoding, expected) in [("zstd", "zstd"), ("gzip", "gzip")] {
            let router = build_router(demo_state(None));
            let request = Request::builder()
                .uri("/v1/feed?geo_mask=1&limit=15")
                .header(ACCEPT_ENCODING, encoding)
                .body(Body::empty())
                .expect("compressed request");
            let response = router.oneshot(request).await.expect("compressed response");
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response
                    .headers()
                    .get(CONTENT_ENCODING)
                    .and_then(|value| value.to_str().ok()),
                Some(expected),
                "expected {expected} content-encoding"
            );
            let bytes = response
                .into_body()
                .collect()
                .await
                .expect("collect compressed body")
                .to_bytes();
            assert!(!bytes.is_empty());
        }
    }
}
