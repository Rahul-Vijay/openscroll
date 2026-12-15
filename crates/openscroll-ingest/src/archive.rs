//! Milestone 3 durable archive: PostgreSQL 17 + `pgvector` via `sqlx`, with an
//! offline in-memory archive implementing identical upsert/query semantics.
//!
//! `xxh3_64` identifiers use all 64 bits, so IDs are mapped to PostgreSQL `BIGINT`
//! with bit-preserving casts (`u64 as i64` / `i64 as u64`) instead of lossy checks.

use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::future::Future;
use std::pin::Pin;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use openscroll_core::contracts::{
    CardSourceRef, ClaimTrackerStatus, EventCluster, FramingPerspective, RawArticle, StoryCard,
};
use openscroll_core::scoring::{ObjectiveScore, VerificationTier};
use openscroll_core::storyline::Storyline;
use openscroll_core::vector::cosine_similarity;
use sqlx::postgres::PgRow;
use sqlx::types::Json;
use sqlx::{PgPool, Row};

/// Embedded idempotent PostgreSQL 17 + `pgvector` schema migration.
pub const INITIAL_MIGRATION_SQL: &str = include_str!("../migrations/001_initial.sql");

/// Errors returned by the durable archive layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchiveError {
    /// A vector was empty, non-finite, or failed `pgvector` literal parsing.
    InvalidVector(String),
    /// JSON serialization or deserialization failed.
    Serialization(String),
    /// The underlying PostgreSQL driver returned an error.
    Database(String),
    /// A stored column contained an unexpected or out-of-range value.
    InvalidData(String),
    /// A numeric identifier or length did not fit its PostgreSQL column type.
    IdOverflow,
}

impl fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVector(message) => write!(f, "invalid vector: {message}"),
            Self::Serialization(message) => write!(f, "serialization error: {message}"),
            Self::Database(message) => write!(f, "database error: {message}"),
            Self::InvalidData(message) => write!(f, "invalid archive data: {message}"),
            Self::IdOverflow => f.write_str("identifier or length out of range"),
        }
    }
}

impl std::error::Error for ArchiveError {}

fn db_error(error: sqlx::Error) -> ArchiveError {
    ArchiveError::Database(error.to_string())
}

/// Bit-preserving `u64 -> BIGINT` conversion for full 64-bit `xxh3_64` IDs.
#[inline]
pub const fn u64_to_pg_bigint(id: u64) -> i64 {
    id as i64
}

/// Bit-preserving `BIGINT -> u64` conversion for full 64-bit `xxh3_64` IDs.
#[inline]
pub const fn pg_bigint_to_u64(id: i64) -> u64 {
    id as u64
}

fn validate_vector(vec: &[f32]) -> Result<(), ArchiveError> {
    if vec.is_empty() {
        return Err(ArchiveError::InvalidVector(
            "vector must not be empty".to_string(),
        ));
    }
    for (index, &value) in vec.iter().enumerate() {
        if !value.is_finite() {
            return Err(ArchiveError::InvalidVector(format!(
                "component {index} is not finite: {value}"
            )));
        }
    }
    Ok(())
}

/// Formats a finite non-empty slice as a `pgvector` text literal (`[0.1,-0.2,...]`).
///
/// Capacity is preallocated for worst-case `f32` formatting with zero intermediate
/// heap allocations.
pub fn format_pgvector(vec: &[f32]) -> Result<String, ArchiveError> {
    validate_vector(vec)?;
    let mut out = String::with_capacity(vec.len().saturating_mul(16).saturating_add(2));
    out.push('[');
    for (index, &value) in vec.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write!(&mut out, "{value}")
            .map_err(|_| ArchiveError::Serialization("failed to format vector".to_string()))?;
    }
    out.push(']');
    Ok(out)
}

/// Parses a bracketed `pgvector` text literal with strict finite-value validation.
pub fn parse_pgvector(literal: &str) -> Result<Vec<f32>, ArchiveError> {
    let trimmed = literal.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .ok_or_else(|| {
            ArchiveError::InvalidVector("vector literal must be bracketed".to_string())
        })?;
    if inner.trim().is_empty() {
        return Err(ArchiveError::InvalidVector(
            "vector literal must not be empty".to_string(),
        ));
    }
    let mut values = Vec::new();
    for part in inner.split(',') {
        let token = part.trim();
        if token.is_empty() {
            return Err(ArchiveError::InvalidVector(
                "empty component in vector literal".to_string(),
            ));
        }
        let value = token.parse::<f32>().map_err(|_| {
            ArchiveError::InvalidVector(format!("invalid vector component: {token}"))
        })?;
        if !value.is_finite() {
            return Err(ArchiveError::InvalidVector(format!(
                "non-finite vector component: {token}"
            )));
        }
        values.push(value);
    }
    Ok(values)
}

fn wire_collapsed_to_i32(count: u32) -> Result<i32, ArchiveError> {
    i32::try_from(count).map_err(|_| ArchiveError::IdOverflow)
}

fn word_count_to_i16(word_count: u16) -> Result<i16, ArchiveError> {
    i16::try_from(word_count).map_err(|_| ArchiveError::IdOverflow)
}

fn usize_to_i64(value: usize) -> Result<i64, ArchiveError> {
    i64::try_from(value).map_err(|_| ArchiveError::IdOverflow)
}

fn verification_tier_to_text(tier: VerificationTier) -> &'static str {
    match tier {
        VerificationTier::Verified => "verified",
        VerificationTier::Developing => "developing",
        VerificationTier::UnverifiedClaim => "unverified_claim",
    }
}

fn parse_verification_tier(text: &str) -> Result<VerificationTier, ArchiveError> {
    match text {
        "verified" => Ok(VerificationTier::Verified),
        "developing" => Ok(VerificationTier::Developing),
        "unverified_claim" => Ok(VerificationTier::UnverifiedClaim),
        other => Err(ArchiveError::InvalidData(format!(
            "unknown verification tier: {other}"
        ))),
    }
}

fn claim_status_to_text(status: ClaimTrackerStatus) -> &'static str {
    match status {
        ClaimTrackerStatus::Corroborated => "corroborated",
        ClaimTrackerStatus::Developing => "developing",
        ClaimTrackerStatus::Disputed => "disputed",
        ClaimTrackerStatus::Unverified => "unverified",
        ClaimTrackerStatus::OfficialRecordOnly => "official_record_only",
    }
}

fn parse_claim_status(text: &str) -> Result<ClaimTrackerStatus, ArchiveError> {
    match text {
        "corroborated" => Ok(ClaimTrackerStatus::Corroborated),
        "developing" => Ok(ClaimTrackerStatus::Developing),
        "disputed" => Ok(ClaimTrackerStatus::Disputed),
        "unverified" => Ok(ClaimTrackerStatus::Unverified),
        "official_record_only" => Ok(ClaimTrackerStatus::OfficialRecordOnly),
        other => Err(ArchiveError::InvalidData(format!(
            "unknown claim tracker status: {other}"
        ))),
    }
}

/// One cosine-similarity hit from `event_clusters` below `min_timestamp`.
#[derive(Debug, Clone, PartialEq)]
pub struct SimilarClusterHit {
    pub cluster_id: u64,
    pub cosine_similarity: f32,
    pub last_material_update_at: i64,
}

type ArchiveFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, ArchiveError>> + Send + 'a>>;

/// Dyn-compatible async durable archive interface.
pub trait ArchiveStore: Send + Sync {
    fn upsert_raw_article<'a>(&'a self, article: &'a RawArticle) -> ArchiveFuture<'a, ()>;

    fn upsert_event_cluster<'a>(&'a self, cluster: &'a EventCluster) -> ArchiveFuture<'a, ()>;

    fn upsert_story_card<'a>(&'a self, card: &'a StoryCard) -> ArchiveFuture<'a, ()>;

    fn upsert_storyline<'a>(&'a self, storyline: &'a Storyline) -> ArchiveFuture<'a, ()>;

    fn get_story_card<'a>(&'a self, story_id: u64) -> ArchiveFuture<'a, Option<StoryCard>>;

    fn recent_story_cards<'a>(
        &'a self,
        region: Option<&'a str>,
        limit: usize,
    ) -> ArchiveFuture<'a, Vec<StoryCard>>;

    fn find_similar_clusters<'a>(
        &'a self,
        query_vec: &'a [f32],
        min_timestamp: i64,
        limit: usize,
    ) -> ArchiveFuture<'a, Vec<SimilarClusterHit>>;
}

/// PostgreSQL 17 + `pgvector` durable archive backed by a `sqlx::PgPool`.
#[derive(Clone)]
pub struct PostgresArchive {
    pool: PgPool,
}

impl PostgresArchive {
    /// Connects to PostgreSQL with the given pool size (clamped to at least 1).
    pub async fn connect(database_url: &str, max_connections: u32) -> Result<Self, ArchiveError> {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .max_connections(max_connections.max(1))
            .connect(database_url)
            .await
            .map_err(db_error)?;
        Ok(Self { pool })
    }

    /// Wraps an existing `PgPool`.
    pub fn from_pool(pool: PgPool) -> Self {
        Self { pool }
    }

    /// Executes the idempotent initial migration inside a single transaction.
    pub async fn run_migrations(&self) -> Result<(), ArchiveError> {
        let mut tx = self.pool.begin().await.map_err(db_error)?;
        sqlx::raw_sql(INITIAL_MIGRATION_SQL)
            .execute(&mut *tx)
            .await
            .map_err(db_error)?;
        tx.commit().await.map_err(db_error)?;
        Ok(())
    }
}

fn row_to_story_card(row: &PgRow) -> Result<StoryCard, ArchiveError> {
    let story_id = pg_bigint_to_u64(row.try_get::<i64, _>("story_id").map_err(db_error)?);
    let cluster_id = pg_bigint_to_u64(row.try_get::<i64, _>("cluster_id").map_err(db_error)?);
    let headline_neutral = row
        .try_get::<String, _>("headline_neutral")
        .map_err(db_error)?;
    let summary_60w = row.try_get::<String, _>("summary_60w").map_err(db_error)?;
    let word_count_i16 = row.try_get::<i16, _>("word_count").map_err(db_error)?;
    let word_count = u16::try_from(word_count_i16)
        .map_err(|_| ArchiveError::InvalidData("word_count out of range".to_string()))?;
    let badge_text = row.try_get::<String, _>("badge").map_err(db_error)?;
    let badge = parse_verification_tier(&badge_text)?;
    let evidence_gap = row
        .try_get::<Option<String>, _>("evidence_gap")
        .map_err(db_error)?;
    let d_frame = row.try_get::<f32, _>("d_frame").map_err(db_error)?;
    let framing_perspectives = row
        .try_get::<Json<Vec<FramingPerspective>>, _>("framing_perspectives")
        .map_err(db_error)?
        .0;
    let status_text = row
        .try_get::<String, _>("claim_tracker_status")
        .map_err(db_error)?;
    let claim_tracker_status = parse_claim_status(&status_text)?;
    let primary_region = row
        .try_get::<String, _>("primary_region")
        .map_err(db_error)?;
    let geo_mask = pg_bigint_to_u64(row.try_get::<i64, _>("geo_mask").map_err(db_error)?);
    let topic_id_i16 = row.try_get::<i16, _>("topic_id").map_err(db_error)?;
    let topic_id = u8::try_from(topic_id_i16)
        .map_err(|_| ArchiveError::InvalidData("topic_id out of range".to_string()))?;
    let controversy_id_i32 = row.try_get::<i32, _>("controversy_id").map_err(db_error)?;
    let controversy_id = u16::try_from(controversy_id_i32)
        .map_err(|_| ArchiveError::InvalidData("controversy_id out of range".to_string()))?;
    let score = row
        .try_get::<Json<ObjectiveScore>, _>("score")
        .map_err(db_error)?
        .0;
    let sources = row
        .try_get::<Json<Vec<CardSourceRef>>, _>("sources")
        .map_err(db_error)?
        .0;
    let published_at = row.try_get::<i64, _>("published_at").map_err(db_error)?;
    let updated_at = row.try_get::<i64, _>("updated_at").map_err(db_error)?;
    Ok(StoryCard {
        story_id,
        cluster_id,
        headline_neutral,
        summary_60w,
        word_count,
        badge,
        evidence_gap,
        d_frame,
        framing_perspectives,
        claim_tracker_status,
        primary_region,
        geo_mask,
        topic_id,
        controversy_id,
        score,
        sources,
        published_at,
        updated_at,
    })
}

impl ArchiveStore for PostgresArchive {
    fn upsert_raw_article<'a>(&'a self, article: &'a RawArticle) -> ArchiveFuture<'a, ()> {
        Box::pin(async move {
            sqlx::query(
                r#"
                INSERT INTO raw_articles (
                    article_id, source_id, url, lang, published_at, title, body_text,
                    citations, ingested_at
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, now())
                ON CONFLICT (article_id) DO UPDATE SET
                    source_id = EXCLUDED.source_id,
                    url = EXCLUDED.url,
                    lang = EXCLUDED.lang,
                    published_at = EXCLUDED.published_at,
                    title = EXCLUDED.title,
                    body_text = EXCLUDED.body_text,
                    citations = EXCLUDED.citations,
                    ingested_at = now()
                "#,
            )
            .bind(u64_to_pg_bigint(article.article_id))
            .bind(&article.source_id)
            .bind(&article.url)
            .bind(&article.lang)
            .bind(article.published_at)
            .bind(&article.title)
            .bind(&article.body_text)
            .bind(Json(&article.citations))
            .execute(&self.pool)
            .await
            .map_err(db_error)?;
            Ok(())
        })
    }

    fn upsert_event_cluster<'a>(&'a self, cluster: &'a EventCluster) -> ArchiveFuture<'a, ()> {
        Box::pin(async move {
            let centroid_literal = format_pgvector(&cluster.centroid_vec)?;
            let wire_collapsed_count = wire_collapsed_to_i32(cluster.wire_collapsed_count)?;
            sqlx::query(
                r#"
                INSERT INTO event_clusters (
                    cluster_id, wire_collapsed_count, parent_groups, outlet_types,
                    geo_scope, entities, centroid_vec, articles,
                    last_material_update_at, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7::text::vector, $8, $9, now())
                ON CONFLICT (cluster_id) DO UPDATE SET
                    wire_collapsed_count = EXCLUDED.wire_collapsed_count,
                    parent_groups = EXCLUDED.parent_groups,
                    outlet_types = EXCLUDED.outlet_types,
                    geo_scope = EXCLUDED.geo_scope,
                    entities = EXCLUDED.entities,
                    centroid_vec = EXCLUDED.centroid_vec,
                    articles = EXCLUDED.articles,
                    last_material_update_at = EXCLUDED.last_material_update_at,
                    updated_at = now()
                "#,
            )
            .bind(u64_to_pg_bigint(cluster.cluster_id))
            .bind(wire_collapsed_count)
            .bind(Json(&cluster.parent_groups))
            .bind(Json(&cluster.outlet_types))
            .bind(Json(&cluster.geo_scope))
            .bind(Json(&cluster.entities))
            .bind(&centroid_literal)
            .bind(Json(&cluster.articles))
            .bind(cluster.last_material_update_at)
            .execute(&self.pool)
            .await
            .map_err(db_error)?;
            Ok(())
        })
    }

    fn upsert_story_card<'a>(&'a self, card: &'a StoryCard) -> ArchiveFuture<'a, ()> {
        Box::pin(async move {
            let word_count = word_count_to_i16(card.word_count)?;
            let topic_id = i16::from(card.topic_id);
            let controversy_id = i32::from(card.controversy_id);
            sqlx::query(
                r#"
                INSERT INTO story_cards (
                    story_id, cluster_id, headline_neutral, summary_60w, word_count,
                    badge, evidence_gap, d_frame, framing_perspectives,
                    claim_tracker_status, primary_region, geo_mask, topic_id,
                    controversy_id, score, sources, published_at, updated_at
                )
                VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15,
                    $16, $17, $18
                )
                ON CONFLICT (story_id) DO UPDATE SET
                    cluster_id = EXCLUDED.cluster_id,
                    headline_neutral = EXCLUDED.headline_neutral,
                    summary_60w = EXCLUDED.summary_60w,
                    word_count = EXCLUDED.word_count,
                    badge = EXCLUDED.badge,
                    evidence_gap = EXCLUDED.evidence_gap,
                    d_frame = EXCLUDED.d_frame,
                    framing_perspectives = EXCLUDED.framing_perspectives,
                    claim_tracker_status = EXCLUDED.claim_tracker_status,
                    primary_region = EXCLUDED.primary_region,
                    geo_mask = EXCLUDED.geo_mask,
                    topic_id = EXCLUDED.topic_id,
                    controversy_id = EXCLUDED.controversy_id,
                    score = EXCLUDED.score,
                    sources = EXCLUDED.sources,
                    published_at = EXCLUDED.published_at,
                    updated_at = EXCLUDED.updated_at
                "#,
            )
            .bind(u64_to_pg_bigint(card.story_id))
            .bind(u64_to_pg_bigint(card.cluster_id))
            .bind(&card.headline_neutral)
            .bind(&card.summary_60w)
            .bind(word_count)
            .bind(verification_tier_to_text(card.badge))
            .bind(card.evidence_gap.as_deref())
            .bind(card.d_frame)
            .bind(Json(&card.framing_perspectives))
            .bind(claim_status_to_text(card.claim_tracker_status))
            .bind(&card.primary_region)
            .bind(u64_to_pg_bigint(card.geo_mask))
            .bind(topic_id)
            .bind(controversy_id)
            .bind(Json(card.score))
            .bind(Json(&card.sources))
            .bind(card.published_at)
            .bind(card.updated_at)
            .execute(&self.pool)
            .await
            .map_err(db_error)?;
            Ok(())
        })
    }

    fn upsert_storyline<'a>(&'a self, storyline: &'a Storyline) -> ArchiveFuture<'a, ()> {
        Box::pin(async move {
            let centroid_literal = format_pgvector(&storyline.centroid_vec)?;
            sqlx::query(
                r#"
                INSERT INTO storylines (
                    storyline_id, title, primary_region, geo_mask, entities,
                    centroid_vec, parent_groups, numeric_facts,
                    best_verification_tier, timeline, created_at, last_seen_at,
                    last_material_update_at
                )
                VALUES (
                    $1, $2, $3, $4, $5, $6::text::vector, $7, $8, $9, $10, $11, $12,
                    $13
                )
                ON CONFLICT (storyline_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    primary_region = EXCLUDED.primary_region,
                    geo_mask = EXCLUDED.geo_mask,
                    entities = EXCLUDED.entities,
                    centroid_vec = EXCLUDED.centroid_vec,
                    parent_groups = EXCLUDED.parent_groups,
                    numeric_facts = EXCLUDED.numeric_facts,
                    best_verification_tier = EXCLUDED.best_verification_tier,
                    timeline = EXCLUDED.timeline,
                    created_at = EXCLUDED.created_at,
                    last_seen_at = EXCLUDED.last_seen_at,
                    last_material_update_at = EXCLUDED.last_material_update_at
                "#,
            )
            .bind(u64_to_pg_bigint(storyline.storyline_id))
            .bind(&storyline.title)
            .bind(&storyline.primary_region)
            .bind(u64_to_pg_bigint(storyline.geo_mask))
            .bind(Json(&storyline.entities))
            .bind(&centroid_literal)
            .bind(Json(&storyline.parent_groups))
            .bind(Json(&storyline.numeric_facts))
            .bind(verification_tier_to_text(storyline.best_verification_tier))
            .bind(Json(&storyline.timeline))
            .bind(storyline.created_at)
            .bind(storyline.last_seen_at)
            .bind(storyline.last_material_update_at)
            .execute(&self.pool)
            .await
            .map_err(db_error)?;
            Ok(())
        })
    }

    fn get_story_card<'a>(&'a self, story_id: u64) -> ArchiveFuture<'a, Option<StoryCard>> {
        Box::pin(async move {
            let row = sqlx::query(
                r#"
                SELECT story_id, cluster_id, headline_neutral, summary_60w, word_count,
                       badge, evidence_gap, d_frame, framing_perspectives,
                       claim_tracker_status, primary_region, geo_mask, topic_id,
                       controversy_id, score, sources, published_at, updated_at
                FROM story_cards
                WHERE story_id = $1
                "#,
            )
            .bind(u64_to_pg_bigint(story_id))
            .fetch_optional(&self.pool)
            .await
            .map_err(db_error)?;
            row.as_ref().map(row_to_story_card).transpose()
        })
    }

    fn recent_story_cards<'a>(
        &'a self,
        region: Option<&'a str>,
        limit: usize,
    ) -> ArchiveFuture<'a, Vec<StoryCard>> {
        Box::pin(async move {
            let limit_i64 = usize_to_i64(limit)?;
            let rows = match region {
                Some(region) => {
                    sqlx::query(
                        r#"
                        SELECT story_id, cluster_id, headline_neutral, summary_60w,
                               word_count, badge, evidence_gap, d_frame,
                               framing_perspectives, claim_tracker_status,
                               primary_region, geo_mask, topic_id, controversy_id,
                               score, sources, published_at, updated_at
                        FROM story_cards
                        WHERE primary_region = $1
                        ORDER BY published_at DESC, story_id DESC
                        LIMIT $2
                        "#,
                    )
                    .bind(region)
                    .bind(limit_i64)
                    .fetch_all(&self.pool)
                    .await
                }
                None => {
                    sqlx::query(
                        r#"
                        SELECT story_id, cluster_id, headline_neutral, summary_60w,
                               word_count, badge, evidence_gap, d_frame,
                               framing_perspectives, claim_tracker_status,
                               primary_region, geo_mask, topic_id, controversy_id,
                               score, sources, published_at, updated_at
                        FROM story_cards
                        ORDER BY published_at DESC, story_id DESC
                        LIMIT $1
                        "#,
                    )
                    .bind(limit_i64)
                    .fetch_all(&self.pool)
                    .await
                }
            }
            .map_err(db_error)?;
            rows.iter().map(row_to_story_card).collect()
        })
    }

    fn find_similar_clusters<'a>(
        &'a self,
        query_vec: &'a [f32],
        min_timestamp: i64,
        limit: usize,
    ) -> ArchiveFuture<'a, Vec<SimilarClusterHit>> {
        Box::pin(async move {
            let query_literal = format_pgvector(query_vec)?;
            let limit_i64 = usize_to_i64(limit)?;
            if limit == 0 {
                return Ok(Vec::new());
            }
            let rows = sqlx::query(
                r#"
                SELECT cluster_id,
                       (1.0 - (centroid_vec <=> $1::text::vector))::double precision
                           AS cosine_similarity,
                       last_material_update_at
                FROM event_clusters
                WHERE centroid_vec IS NOT NULL
                  AND last_material_update_at >= $2
                ORDER BY centroid_vec <=> $1::text::vector ASC, cluster_id ASC
                LIMIT $3
                "#,
            )
            .bind(&query_literal)
            .bind(min_timestamp)
            .bind(limit_i64)
            .fetch_all(&self.pool)
            .await
            .map_err(db_error)?;
            let mut hits = Vec::with_capacity(rows.len());
            for row in &rows {
                let cluster_id =
                    pg_bigint_to_u64(row.try_get::<i64, _>("cluster_id").map_err(db_error)?);
                let raw_similarity = row
                    .try_get::<f64, _>("cosine_similarity")
                    .map_err(db_error)? as f32;
                let cosine_similarity = if raw_similarity.is_finite() {
                    raw_similarity.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let last_material_update_at = row
                    .try_get::<i64, _>("last_material_update_at")
                    .map_err(db_error)?;
                hits.push(SimilarClusterHit {
                    cluster_id,
                    cosine_similarity,
                    last_material_update_at,
                });
            }
            Ok(hits)
        })
    }
}

#[derive(Default)]
struct InMemoryState {
    raw_articles: HashMap<u64, RawArticle>,
    event_clusters: HashMap<u64, EventCluster>,
    story_cards: HashMap<u64, StoryCard>,
    storylines: HashMap<u64, Storyline>,
}

/// Thread-safe in-memory archive with the same upsert and query semantics as Postgres.
#[derive(Default)]
pub struct InMemoryArchive {
    inner: RwLock<InMemoryState>,
}

impl InMemoryArchive {
    pub fn new() -> Self {
        Self::default()
    }

    fn read_state(&self) -> RwLockReadGuard<'_, InMemoryState> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write_state(&self) -> RwLockWriteGuard<'_, InMemoryState> {
        self.inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn raw_article(&self, article_id: u64) -> Option<RawArticle> {
        self.read_state().raw_articles.get(&article_id).cloned()
    }

    pub fn event_cluster(&self, cluster_id: u64) -> Option<EventCluster> {
        self.read_state().event_clusters.get(&cluster_id).cloned()
    }

    pub fn storyline(&self, storyline_id: u64) -> Option<Storyline> {
        self.read_state().storylines.get(&storyline_id).cloned()
    }
}

impl ArchiveStore for InMemoryArchive {
    fn upsert_raw_article<'a>(&'a self, article: &'a RawArticle) -> ArchiveFuture<'a, ()> {
        Box::pin(async move {
            let mut state = self.write_state();
            state
                .raw_articles
                .insert(article.article_id, article.clone());
            Ok(())
        })
    }

    fn upsert_event_cluster<'a>(&'a self, cluster: &'a EventCluster) -> ArchiveFuture<'a, ()> {
        Box::pin(async move {
            validate_vector(&cluster.centroid_vec)?;
            wire_collapsed_to_i32(cluster.wire_collapsed_count)?;
            let mut state = self.write_state();
            state
                .event_clusters
                .insert(cluster.cluster_id, cluster.clone());
            Ok(())
        })
    }

    fn upsert_story_card<'a>(&'a self, card: &'a StoryCard) -> ArchiveFuture<'a, ()> {
        Box::pin(async move {
            word_count_to_i16(card.word_count)?;
            let mut state = self.write_state();
            state.story_cards.insert(card.story_id, card.clone());
            Ok(())
        })
    }

    fn upsert_storyline<'a>(&'a self, storyline: &'a Storyline) -> ArchiveFuture<'a, ()> {
        Box::pin(async move {
            validate_vector(&storyline.centroid_vec)?;
            let mut state = self.write_state();
            state
                .storylines
                .insert(storyline.storyline_id, storyline.clone());
            Ok(())
        })
    }

    fn get_story_card<'a>(&'a self, story_id: u64) -> ArchiveFuture<'a, Option<StoryCard>> {
        Box::pin(async move {
            let state = self.read_state();
            Ok(state.story_cards.get(&story_id).cloned())
        })
    }

    fn recent_story_cards<'a>(
        &'a self,
        region: Option<&'a str>,
        limit: usize,
    ) -> ArchiveFuture<'a, Vec<StoryCard>> {
        Box::pin(async move {
            usize_to_i64(limit)?;
            let state = self.read_state();
            let mut cards: Vec<StoryCard> = state
                .story_cards
                .values()
                .filter(|card| match region {
                    Some(expected) => card.primary_region.as_str() == expected,
                    None => true,
                })
                .cloned()
                .collect();
            cards.sort_by(|left, right| {
                right
                    .published_at
                    .cmp(&left.published_at)
                    .then_with(|| right.story_id.cmp(&left.story_id))
            });
            cards.truncate(limit);
            Ok(cards)
        })
    }

    fn find_similar_clusters<'a>(
        &'a self,
        query_vec: &'a [f32],
        min_timestamp: i64,
        limit: usize,
    ) -> ArchiveFuture<'a, Vec<SimilarClusterHit>> {
        Box::pin(async move {
            validate_vector(query_vec)?;
            usize_to_i64(limit)?;
            if limit == 0 {
                return Ok(Vec::new());
            }
            let state = self.read_state();
            let mut hits: Vec<SimilarClusterHit> = state
                .event_clusters
                .values()
                .filter(|cluster| cluster.last_material_update_at >= min_timestamp)
                .map(|cluster| SimilarClusterHit {
                    cluster_id: cluster.cluster_id,
                    cosine_similarity: cosine_similarity(query_vec, &cluster.centroid_vec),
                    last_material_update_at: cluster.last_material_update_at,
                })
                .collect();
            hits.sort_by(|left, right| {
                right
                    .cosine_similarity
                    .total_cmp(&left.cosine_similarity)
                    .then_with(|| left.cluster_id.cmp(&right.cluster_id))
            });
            hits.truncate(limit);
            Ok(hits)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openscroll_core::contracts::GeoScope;
    use openscroll_core::scoring::OutletType;
    use openscroll_core::storyline::{MaterialUpdateKind, TimelineNode};

    const T0: i64 = 1_700_000_000;

    fn sample_article(article_id: u64, source_id: &str, url: &str) -> RawArticle {
        RawArticle {
            article_id,
            source_id: source_id.to_string(),
            url: url.to_string(),
            lang: "en".to_string(),
            published_at: T0,
            title: "Neutral headline".to_string(),
            body_text: "Grounded body text with 1,200 units.".to_string(),
            citations: vec!["https://example.test/primary".to_string()],
        }
    }

    fn sample_cluster(cluster_id: u64, centroid_vec: Vec<f32>, timestamp: i64) -> EventCluster {
        let article = sample_article(
            RawArticle::compute_id("the_hindu_national", "https://example.test/a"),
            "the_hindu_national",
            "https://example.test/a",
        );
        EventCluster {
            cluster_id,
            articles: vec![article],
            wire_collapsed_count: 3,
            parent_groups: vec!["grp_hindu".to_string()],
            outlet_types: vec![OutletType::RegionalLocal],
            geo_scope: GeoScope {
                primary_region: "IN-KA-BLR".to_string(),
                region_ids: vec!["IN-KA-BLR".to_string(), "IN".to_string()],
                geo_mask: 0b1011,
            },
            entities: vec!["Karnataka".to_string()],
            centroid_vec,
            last_material_update_at: timestamp,
        }
    }

    fn sample_objective() -> ObjectiveScore {
        ObjectiveScore {
            s_obj: 6.4,
            livelihood: 7.5,
            evidence: 7.0,
            breadth_norm: 5.2,
            freshness: 0.8,
            verification_tier: VerificationTier::Verified,
            rumor_capped: false,
            under_reported_boosted: false,
            emergency_eligible: false,
        }
    }

    fn sample_card(story_id: u64, cluster_id: u64, region: &str, published_at: i64) -> StoryCard {
        StoryCard {
            story_id,
            cluster_id,
            headline_neutral: "Neutral headline".to_string(),
            summary_60w: "A neutral fifty-five word summary grounded in verified sources."
                .to_string(),
            word_count: 55,
            badge: VerificationTier::Verified,
            evidence_gap: None,
            d_frame: 0.31,
            framing_perspectives: vec![FramingPerspective {
                outlet_name: "The Hindu".to_string(),
                parent_group: "grp_hindu".to_string(),
                focus_summary: "Focuses on regional implementation.".to_string(),
                source_url: "https://example.test/a".to_string(),
            }],
            claim_tracker_status: ClaimTrackerStatus::Corroborated,
            primary_region: region.to_string(),
            geo_mask: 0b1011,
            topic_id: 4,
            controversy_id: 12,
            score: sample_objective(),
            sources: vec![CardSourceRef {
                source_id: "the_hindu_blr".to_string(),
                source_name: "The Hindu (Bengaluru)".to_string(),
                parent_group: "grp_hindu".to_string(),
                outlet_type: OutletType::RegionalLocal,
                url: "https://example.test/a".to_string(),
            }],
            published_at,
            updated_at: published_at + 900,
        }
    }

    fn sample_storyline(storyline_id: u64) -> Storyline {
        Storyline {
            storyline_id,
            title: "RBI repo rate cut".to_string(),
            primary_region: "IN".to_string(),
            geo_mask: 0b1,
            entities: vec!["RBI".to_string(), "Repo Rate".to_string()],
            centroid_vec: vec![1.0, 0.0, 0.0],
            parent_groups: vec!["grp_rbi_press".to_string()],
            numeric_facts: vec!["25".to_string(), "6.00".to_string()],
            best_verification_tier: VerificationTier::Verified,
            timeline: vec![TimelineNode {
                cluster_id: 10,
                headline: "RBI cuts repo rate by 25 bps".to_string(),
                timestamp: T0,
                primary_region: "IN".to_string(),
                verification_tier: VerificationTier::Verified,
                parent_group_count: 1,
                material_update: true,
                reasons: vec![MaterialUpdateKind::InitialEvent],
            }],
            created_at: T0,
            last_seen_at: T0,
            last_material_update_at: T0,
        }
    }

    #[test]
    fn initial_migration_sql_defines_tables_vectors_and_hnsw_indexes() {
        let lowered = INITIAL_MIGRATION_SQL.to_ascii_lowercase();
        assert!(lowered.contains("create extension if not exists vector;"));
        for table in [
            "create table if not exists raw_articles",
            "create table if not exists event_clusters",
            "create table if not exists story_cards",
            "create table if not exists storylines",
        ] {
            assert!(lowered.contains(table), "missing {table}");
        }
        assert!(lowered.contains("centroid_vec vector(1024)"));
        assert_eq!(
            lowered
                .matches("using hnsw (centroid_vec vector_cosine_ops)")
                .count(),
            2
        );
        assert!(lowered.contains("using hnsw (centroid_vec vector_cosine_ops);"));
        assert!(lowered.contains("references event_clusters(cluster_id)"));
        assert!(lowered.contains("on raw_articles (source_id, published_at desc)"));
        assert!(lowered.contains("on story_cards (primary_region, published_at desc)"));
        assert!(lowered.contains("on story_cards (published_at desc)"));
        assert_eq!(
            lowered
                .matches("on event_clusters (last_material_update_at desc)")
                .count(),
            1
        );
        assert_eq!(
            lowered
                .matches("on storylines (last_material_update_at desc)")
                .count(),
            1
        );
    }

    #[test]
    fn pgvector_format_and_parse_round_trip() {
        let values = vec![0.5_f32, -0.25, 1.0, 0.0, 0.1, -12.5];
        let literal = format_pgvector(&values).expect("format vector");
        assert_eq!(literal, "[0.5,-0.25,1,0,0.1,-12.5]");
        let parsed = parse_pgvector(&literal).expect("parse vector");
        assert_eq!(parsed, values);

        let spaced = parse_pgvector("  [ 1.5 , -2.5 , 0 ]  ").expect("parse spaced");
        assert_eq!(spaced, vec![1.5, -2.5, 0.0]);

        let wide: Vec<f32> = (0..1024)
            .map(|i| ((i as f32) * 0.017 - 0.5).sin())
            .collect();
        let wide_literal = format_pgvector(&wide).expect("format wide");
        let wide_back = parse_pgvector(&wide_literal).expect("parse wide");
        assert_eq!(wide_back, wide);
    }

    #[test]
    fn pgvector_helpers_reject_empty_non_finite_and_malformed_inputs() {
        assert!(matches!(
            format_pgvector(&[]),
            Err(ArchiveError::InvalidVector(_))
        ));
        assert!(matches!(
            format_pgvector(&[1.0, f32::NAN]),
            Err(ArchiveError::InvalidVector(_))
        ));
        assert!(matches!(
            format_pgvector(&[f32::INFINITY]),
            Err(ArchiveError::InvalidVector(_))
        ));
        assert!(matches!(
            format_pgvector(&[f32::NEG_INFINITY]),
            Err(ArchiveError::InvalidVector(_))
        ));

        for malformed in [
            "",
            "1,2",
            "[1,2",
            "1,2]",
            "[]",
            "[ ]",
            "[1,,2]",
            "[1,abc]",
            "[1 2]",
            "[NaN]",
            "[inf]",
            "[Infinity]",
            "[[1,2]]",
            "[1,2,]",
        ] {
            assert!(
                matches!(
                    parse_pgvector(malformed),
                    Err(ArchiveError::InvalidVector(_))
                ),
                "expected invalid vector for {malformed:?}"
            );
        }
    }

    #[test]
    fn id_conversion_preserves_all_64_bits() {
        let computed = RawArticle::compute_id("the_hindu_national", "https://example.test/a");
        let ids = [
            0_u64,
            1,
            42,
            u64::MAX,
            1_u64 << 63,
            (1_u64 << 63) | 1,
            (1_u64 << 63) | 0x5A5A_5A5A,
            u64::MAX - 1,
            computed,
        ];
        for id in ids {
            let encoded = u64_to_pg_bigint(id);
            assert_eq!(pg_bigint_to_u64(encoded), id);
            assert_eq!(pg_bigint_to_u64(u64_to_pg_bigint(id)), id);
        }
        assert_eq!(u64_to_pg_bigint(1_u64 << 63), i64::MIN);
        assert_eq!(pg_bigint_to_u64(-1_i64), u64::MAX);
    }

    #[tokio::test]
    async fn in_memory_archive_round_trips_all_contracts_with_idempotent_upserts() {
        let archive = InMemoryArchive::new();

        let high_bit = 1_u64 << 63;
        let article_id = u64::MAX - 3;
        let mut article =
            sample_article(article_id, "the_hindu_national", "https://example.test/a");
        archive
            .upsert_raw_article(&article)
            .await
            .expect("upsert article");
        assert_eq!(archive.raw_article(article_id), Some(article.clone()));
        article.title = "Updated neutral headline".to_string();
        archive
            .upsert_raw_article(&article)
            .await
            .expect("re-upsert article");
        assert_eq!(archive.raw_article(article_id), Some(article));

        let cluster_id = high_bit | 42;
        let mut cluster = sample_cluster(cluster_id, vec![1.0, 0.0, 0.0], T0);
        archive
            .upsert_event_cluster(&cluster)
            .await
            .expect("upsert cluster");
        assert_eq!(archive.event_cluster(cluster_id), Some(cluster.clone()));
        cluster.wire_collapsed_count = 9;
        cluster.last_material_update_at = T0 + 60;
        archive
            .upsert_event_cluster(&cluster)
            .await
            .expect("re-upsert cluster");
        let stored_cluster = archive.event_cluster(cluster_id).expect("cluster stored");
        assert_eq!(stored_cluster.wire_collapsed_count, 9);
        assert_eq!(stored_cluster.last_material_update_at, T0 + 60);

        let bad_cluster = sample_cluster(cluster_id + 1, Vec::new(), T0);
        assert!(matches!(
            archive.upsert_event_cluster(&bad_cluster).await,
            Err(ArchiveError::InvalidVector(_))
        ));

        let mut storyline = sample_storyline(high_bit | 7);
        archive
            .upsert_storyline(&storyline)
            .await
            .expect("upsert storyline");
        assert_eq!(
            archive.storyline(storyline.storyline_id),
            Some(storyline.clone())
        );
        storyline.title = "RBI repo rate cut: day 2".to_string();
        storyline.last_material_update_at = T0 + 3600;
        archive
            .upsert_storyline(&storyline)
            .await
            .expect("re-upsert storyline");
        let stored_storyline = archive
            .storyline(storyline.storyline_id)
            .expect("storyline stored");
        assert_eq!(stored_storyline.title, "RBI repo rate cut: day 2");
        assert_eq!(stored_storyline.last_material_update_at, T0 + 3600);

        let bad_storyline = Storyline {
            centroid_vec: vec![0.0, f32::NAN],
            ..sample_storyline(1)
        };
        assert!(matches!(
            archive.upsert_storyline(&bad_storyline).await,
            Err(ArchiveError::InvalidVector(_))
        ));

        let story_id = high_bit | 99;
        let mut card = sample_card(story_id, cluster_id, "IN-KA-BLR", T0);
        card.evidence_gap = Some("Single unverified source".to_string());
        archive.upsert_story_card(&card).await.expect("upsert card");
        assert_eq!(
            archive.get_story_card(story_id).await.expect("get card"),
            Some(card.clone())
        );
        card.headline_neutral = "Updated neutral headline".to_string();
        card.updated_at += 120;
        archive
            .upsert_story_card(&card)
            .await
            .expect("re-upsert card");
        assert_eq!(
            archive
                .get_story_card(story_id)
                .await
                .expect("get re-upserted"),
            Some(card)
        );
        assert_eq!(
            archive
                .get_story_card(story_id + 1000)
                .await
                .expect("missing card"),
            None
        );

        let invalid_card = StoryCard {
            word_count: u16::MAX,
            ..sample_card(5, cluster_id, "IN-KA-BLR", T0)
        };
        assert_eq!(
            archive.upsert_story_card(&invalid_card).await,
            Err(ArchiveError::IdOverflow)
        );
    }

    #[tokio::test]
    async fn in_memory_recent_story_cards_filters_regions_orders_and_limits() {
        let archive = InMemoryArchive::new();
        let region_a = "IN-KA-BLR";
        let region_b = "IN-TN";
        let cards = [
            sample_card(1, 10, region_a, T0),
            sample_card(2, 10, region_a, T0 + 200),
            sample_card(3, 10, region_b, T0 + 150),
            sample_card(4, 10, region_a, T0 + 200),
        ];
        for card in &cards {
            archive.upsert_story_card(card).await.expect("upsert card");
        }

        let region_a_cards = archive
            .recent_story_cards(Some(region_a), 10)
            .await
            .expect("region cards");
        let ids: Vec<u64> = region_a_cards.iter().map(|card| card.story_id).collect();
        assert_eq!(ids, vec![4, 2, 1]);

        let limited = archive
            .recent_story_cards(Some(region_a), 2)
            .await
            .expect("limited cards");
        let limited_ids: Vec<u64> = limited.iter().map(|card| card.story_id).collect();
        assert_eq!(limited_ids, vec![4, 2]);

        let all_cards = archive
            .recent_story_cards(None, 10)
            .await
            .expect("all cards");
        let all_ids: Vec<u64> = all_cards.iter().map(|card| card.story_id).collect();
        assert_eq!(all_ids, vec![4, 2, 3, 1]);

        assert!(
            archive
                .recent_story_cards(Some("UNKNOWN"), 10)
                .await
                .expect("unknown region")
                .is_empty()
        );
        assert!(
            archive
                .recent_story_cards(None, 0)
                .await
                .expect("zero limit")
                .is_empty()
        );
    }

    #[tokio::test]
    async fn in_memory_find_similar_clusters_ranks_by_cosine_and_cuts_off_timestamp() {
        let archive = InMemoryArchive::new();
        let clusters = [
            sample_cluster(10, vec![1.0, 0.0, 0.0], 100),
            sample_cluster(20, vec![0.8, 0.6, 0.0], 200),
            sample_cluster(30, vec![0.0, 1.0, 0.0], 300),
            sample_cluster(40, vec![-1.0, 0.0, 0.0], 400),
            sample_cluster(50, vec![0.8, 0.6, 0.0], 500),
        ];
        for cluster in &clusters {
            archive
                .upsert_event_cluster(cluster)
                .await
                .expect("upsert cluster");
        }

        let query = [1.0_f32, 0.0, 0.0];
        let hits = archive
            .find_similar_clusters(&query, 0, 10)
            .await
            .expect("all hits");
        let ids: Vec<u64> = hits.iter().map(|hit| hit.cluster_id).collect();
        assert_eq!(ids, vec![10, 20, 50, 30, 40]);
        assert!((hits[0].cosine_similarity - 1.0).abs() < 1e-6);
        assert!((hits[1].cosine_similarity - 0.8).abs() < 1e-5);
        assert!((hits[2].cosine_similarity - 0.8).abs() < 1e-5);
        assert!(hits[3].cosine_similarity.abs() < 1e-6);
        assert!((hits[4].cosine_similarity + 1.0).abs() < 1e-6);
        assert_eq!(hits[0].last_material_update_at, 100);
        assert_eq!(hits[4].last_material_update_at, 400);

        let cutoff_hits = archive
            .find_similar_clusters(&query, 150, 2)
            .await
            .expect("cutoff hits");
        let cutoff_ids: Vec<u64> = cutoff_hits.iter().map(|hit| hit.cluster_id).collect();
        assert_eq!(cutoff_ids, vec![20, 50]);
        assert_eq!(cutoff_hits[0].last_material_update_at, 200);
        assert_eq!(cutoff_hits[1].last_material_update_at, 500);

        assert!(
            archive
                .find_similar_clusters(&query, 0, 0)
                .await
                .expect("zero limit hits")
                .is_empty()
        );
        assert!(
            archive
                .find_similar_clusters(&query, 10_000, 10)
                .await
                .expect("no recent hits")
                .is_empty()
        );
        assert!(matches!(
            archive.find_similar_clusters(&[], 0, 10).await,
            Err(ArchiveError::InvalidVector(_))
        ));
        assert!(matches!(
            archive
                .find_similar_clusters(&[f32::NAN, 0.0, 0.0], 0, 10)
                .await,
            Err(ArchiveError::InvalidVector(_))
        ));
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing at PostgreSQL 17 with pgvector"]
    async fn postgres_live_round_trip() {
        let Ok(database_url) = std::env::var("DATABASE_URL") else {
            eprintln!("DATABASE_URL not set; skipping live Postgres archive test");
            return;
        };

        let archive = PostgresArchive::connect(&database_url, 4)
            .await
            .expect("connect to PostgreSQL");
        archive.run_migrations().await.expect("run migrations");
        archive
            .run_migrations()
            .await
            .expect("run migrations idempotently");

        let live_region = "ZZ-ARCHIVE-LIVE";
        let high_bit = 1_u64 << 63;
        let cluster_main_id = high_bit | 0x100;
        let cluster_near_id = high_bit | 0x101;
        let story_id = 0x200;
        let storyline_id = 0x300;
        let base_ts = 4_000_000_000_i64;

        let article = sample_article(
            RawArticle::compute_id("archive_live", "https://example.test/live"),
            "archive_live",
            "https://example.test/live",
        );
        archive
            .upsert_raw_article(&article)
            .await
            .expect("upsert raw article");

        let mut axis_vec = vec![0.0_f32; 1024];
        axis_vec[0] = 1.0;
        let mut near_vec = vec![0.0_f32; 1024];
        near_vec[0] = 0.8;
        near_vec[1] = 0.6;

        let cluster_main = sample_cluster(cluster_main_id, axis_vec.clone(), base_ts + 100);
        let cluster_near = sample_cluster(cluster_near_id, near_vec.clone(), base_ts + 200);
        archive
            .upsert_event_cluster(&cluster_main)
            .await
            .expect("upsert cluster main");
        archive
            .upsert_event_cluster(&cluster_near)
            .await
            .expect("upsert cluster near");

        let mut card = sample_card(story_id, cluster_main_id, live_region, base_ts + 100);
        card.evidence_gap = Some("Live archive evidence gap".to_string());
        archive
            .upsert_story_card(&card)
            .await
            .expect("upsert story card");
        card.headline_neutral = "Updated live headline".to_string();
        card.updated_at = base_ts + 500;
        archive
            .upsert_story_card(&card)
            .await
            .expect("re-upsert story card");
        let fetched = archive
            .get_story_card(story_id)
            .await
            .expect("get story card")
            .expect("story card exists");
        assert_eq!(fetched, card);

        let recent = archive
            .recent_story_cards(Some(live_region), 5)
            .await
            .expect("recent cards");
        assert_eq!(recent, vec![card]);

        let mut storyline = sample_storyline(storyline_id);
        storyline.centroid_vec = axis_vec.clone();
        storyline.title = "Live migration storyline".to_string();
        archive
            .upsert_storyline(&storyline)
            .await
            .expect("upsert storyline");
        archive
            .upsert_storyline(&storyline)
            .await
            .expect("re-upsert storyline");

        let hits = archive
            .find_similar_clusters(&axis_vec, base_ts, 2)
            .await
            .expect("similar clusters");
        let ids: Vec<u64> = hits.iter().map(|hit| hit.cluster_id).collect();
        assert_eq!(ids, vec![cluster_main_id, cluster_near_id]);
        assert!((hits[0].cosine_similarity - 1.0).abs() < 1e-4);
        assert!((hits[1].cosine_similarity - 0.8).abs() < 1e-4);
        assert_eq!(hits[0].last_material_update_at, base_ts + 100);
        assert_eq!(hits[1].last_material_update_at, base_ts + 200);
    }
}
