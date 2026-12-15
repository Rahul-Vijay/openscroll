//! Stage 01C: Multilingual event clustering backed by `usearch` HNSW.
//!
//! Maintains one L2-normalized centroid per active event cluster inside a sliding
//! temporal window (`Δt ≤ 36h`). Candidate clusters are retrieved from a quantized
//! HNSW index (`i8` cosine or 1-bit binary Hamming) and every candidate is verified
//! with exact `f32` cosine similarity plus an NER entity-overlap guard:
//!
//! - merge if `cos(v_a, centroid_c) >= 0.86`, or
//! - merge if `cos(v_a, centroid_c) >= 0.80` and `|E_a ∩ E_c| >= 1`.

use std::fmt;

use openscroll_core::contracts::{EventCluster, GeoScope, RawArticle};
use openscroll_core::registry::{OwnershipGraph, RegistryError, SourceRegistry};
use usearch::{Index, IndexOptions, MetricKind, ScalarKind, b1x8};

/// Default sliding temporal cluster window: 36 hours.
pub const DEFAULT_CLUSTER_WINDOW_SECS: i64 = 36 * 3600;
/// Default BGE-M3 embedding dimensionality.
pub const DEFAULT_CLUSTER_DIMS: usize = 1024;
/// Default unconditional merge cosine threshold.
pub const DEFAULT_CLUSTER_COSINE_HIGH: f32 = 0.86;
/// Default guarded-band merge cosine threshold (requires entity overlap).
pub const DEFAULT_CLUSTER_COSINE_GUARDED: f32 = 0.80;
/// Default minimum entity overlap inside the guarded cosine band.
pub const DEFAULT_CLUSTER_MIN_ENTITY_OVERLAP: usize = 1;
/// Default HNSW top-K candidate count.
pub const DEFAULT_CLUSTER_TOP_K: usize = 16;

/// Initial HNSW capacity reservation; grows by 2× when saturated.
const INITIAL_INDEX_CAPACITY: usize = 256;
const HNSW_CONNECTIVITY: usize = 16;
const HNSW_EXPANSION_ADD: usize = 128;
const HNSW_EXPANSION_SEARCH: usize = 64;

/// Quantization mode of the underlying `usearch` HNSW index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexQuantization {
    /// 8-bit signed scalar quantization (`ScalarKind::I8`, cosine metric, 4× smaller than `f32`).
    I8,
    /// 1-bit binary quantization (`ScalarKind::B1`, Hamming metric, 32× smaller than `f32`).
    Binary1Bit,
}

/// Configuration for the Stage 01C event clusterer.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterConfig {
    pub dims: usize,
    pub window_secs: i64,
    pub cosine_high: f32,
    pub cosine_guarded: f32,
    pub min_entity_overlap: usize,
    pub top_k: usize,
    pub quantization: IndexQuantization,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            dims: DEFAULT_CLUSTER_DIMS,
            window_secs: DEFAULT_CLUSTER_WINDOW_SECS,
            cosine_high: DEFAULT_CLUSTER_COSINE_HIGH,
            cosine_guarded: DEFAULT_CLUSTER_COSINE_GUARDED,
            min_entity_overlap: DEFAULT_CLUSTER_MIN_ENTITY_OVERLAP,
            top_k: DEFAULT_CLUSTER_TOP_K,
            quantization: IndexQuantization::I8,
        }
    }
}

/// One article plus its multilingual embedding and extracted metadata ready for clustering.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterArticleInput {
    pub article: RawArticle,
    pub embedding: Vec<f32>,
    pub entities: Vec<String>,
    pub geo_scope: GeoScope,
    pub wire_collapsed_count: u32,
}

/// Outcome of ingesting one article into the clusterer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClusterDecision {
    /// The article started a new event cluster.
    NewCluster { cluster_id: u64 },
    /// The article merged into an existing cluster after exact verification.
    MergedInto {
        cluster_id: u64,
        cosine: f32,
        entity_overlap: usize,
    },
}

/// Errors returned by the Stage 01C clusterer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClusterError {
    /// Embedding length did not match the configured dimensionality.
    InvalidDimensions { expected: usize, actual: usize },
    /// Embedding was empty or had a zero/non-finite L2 norm.
    EmptyEmbedding,
    /// The underlying `usearch` HNSW index returned an error.
    Index(String),
    /// Ownership collapse failed against the public registries.
    Registry(RegistryError),
}

impl fmt::Display for ClusterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { expected, actual } => {
                write!(f, "invalid embedding dimensions: expected {expected}, got {actual}")
            }
            Self::EmptyEmbedding => {
                f.write_str("embedding is empty or has a zero/non-finite L2 norm")
            }
            Self::Index(message) => write!(f, "usearch index error: {message}"),
            Self::Registry(err) => write!(f, "registry error: {err}"),
        }
    }
}

impl std::error::Error for ClusterError {}

impl From<RegistryError> for ClusterError {
    fn from(err: RegistryError) -> Self {
        Self::Registry(err)
    }
}

/// Active cluster state kept in Rust memory for exact `f32` verification and export.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterState {
    pub cluster_id: u64,
    pub articles: Vec<RawArticle>,
    /// Earliest article timestamp used for the sliding window check.
    pub anchor_time: i64,
    pub last_material_update_at: i64,
    /// Running L2-normalized centroid in exact `f32`.
    pub centroid: Vec<f32>,
    pub entities: Vec<String>,
    pub geo_scope: GeoScope,
    pub wire_collapsed_count: u32,
}

/// Stage 01C event clusterer backed by a `usearch` HNSW index.
pub struct EventClusterer {
    config: ClusterConfig,
    index: Index,
    clusters: std::collections::HashMap<u64, ClusterState>,
    next_cluster_id: u64,
    i8_scratch: Vec<i8>,
    b1_scratch: Vec<u8>,
}

impl EventClusterer {
    /// Creates a new clusterer with a quantized HNSW index sized for `config.dims`.
    pub fn new(config: ClusterConfig) -> Result<Self, ClusterError> {
        if config.dims == 0 {
            return Err(ClusterError::EmptyEmbedding);
        }
        let options = IndexOptions {
            dimensions: config.dims,
            metric: match config.quantization {
                IndexQuantization::I8 => MetricKind::Cos,
                IndexQuantization::Binary1Bit => MetricKind::Hamming,
            },
            quantization: match config.quantization {
                IndexQuantization::I8 => ScalarKind::I8,
                IndexQuantization::Binary1Bit => ScalarKind::B1,
            },
            connectivity: HNSW_CONNECTIVITY,
            expansion_add: HNSW_EXPANSION_ADD,
            expansion_search: HNSW_EXPANSION_SEARCH,
            multi: false,
        };
        let index = Index::new(&options).map_err(index_error)?;
        index
            .reserve(INITIAL_INDEX_CAPACITY)
            .map_err(index_error)?;
        let quantization = config.quantization;
        let dims = config.dims;
        Ok(Self {
            config,
            index,
            clusters: std::collections::HashMap::new(),
            next_cluster_id: 1,
            i8_scratch: match quantization {
                IndexQuantization::I8 => Vec::with_capacity(dims),
                IndexQuantization::Binary1Bit => Vec::new(),
            },
            b1_scratch: match quantization {
                IndexQuantization::I8 => Vec::new(),
                IndexQuantization::Binary1Bit => Vec::with_capacity(dims.div_ceil(8)),
            },
        })
    }

    /// Number of active clusters retained in memory.
    #[inline]
    pub fn cluster_count(&self) -> usize {
        self.clusters.len()
    }

    /// Looks up an active cluster by its deterministic id.
    #[inline]
    pub fn get_cluster(&self, cluster_id: u64) -> Option<&ClusterState> {
        self.clusters.get(&cluster_id)
    }

    /// Ingests one article, merging it into the best qualifying cluster or creating a new one.
    pub fn ingest(&mut self, mut input: ClusterArticleInput) -> Result<ClusterDecision, ClusterError> {
        let dims = self.config.dims;
        if input.embedding.is_empty() {
            return Err(ClusterError::EmptyEmbedding);
        }
        if input.embedding.len() != dims {
            return Err(ClusterError::InvalidDimensions {
                expected: dims,
                actual: input.embedding.len(),
            });
        }
        normalize_in_place(&mut input.embedding)?;

        let candidates = search_index(
            &self.index,
            self.config.quantization,
            &mut self.i8_scratch,
            &mut self.b1_scratch,
            &input.embedding,
            self.config.top_k,
        )?;

        let window_secs = self.config.window_secs.max(0) as u64;
        let article = &input.article;
        let mut best: Option<(u64, f32, usize)> = None;
        for cluster_id in candidates {
            let Some(cluster) = self.clusters.get(&cluster_id) else {
                continue;
            };
            if article.published_at.abs_diff(cluster.anchor_time) > window_secs {
                continue;
            }
            let cosine = dot(&input.embedding, &cluster.centroid).clamp(-1.0, 1.0);
            if !cosine.is_finite() || cosine < self.config.cosine_guarded {
                continue;
            }
            let overlap = entity_overlap(&input.entities, &cluster.entities);
            let qualifies = cosine >= self.config.cosine_high
                || overlap >= self.config.min_entity_overlap;
            if !qualifies {
                continue;
            }
            let is_better = match best {
                None => true,
                Some((best_id, best_cos, _)) => {
                    cosine > best_cos || (cosine == best_cos && cluster_id < best_id)
                }
            };
            if is_better {
                best = Some((cluster_id, cosine, overlap));
            }
        }

        if let Some((cluster_id, cosine, overlap)) = best {
            let Some(cluster) = self.clusters.get_mut(&cluster_id) else {
                unreachable!("selected cluster id must exist");
            };
            let count = cluster.articles.len() as f32;
            let next_count = count + 1.0;
            for (centroid, &value) in cluster.centroid.iter_mut().zip(input.embedding.iter()) {
                *centroid = (*centroid * count + value) / next_count;
            }
            normalize_in_place(&mut cluster.centroid)?;
            if input.article.published_at < cluster.anchor_time {
                cluster.anchor_time = input.article.published_at;
            }
            if input.article.published_at > cluster.last_material_update_at {
                cluster.last_material_update_at = input.article.published_at;
            }
            add_entities(&mut cluster.entities, &input.entities);
            merge_geo_scope(&mut cluster.geo_scope, input.geo_scope);
            cluster.wire_collapsed_count = cluster
                .wire_collapsed_count
                .saturating_add(input.wire_collapsed_count);
            cluster.articles.push(input.article);

            self.index.remove(cluster_id).map_err(index_error)?;
            ensure_index_capacity(&self.index)?;
            add_index(
                &self.index,
                self.config.quantization,
                &mut self.i8_scratch,
                &mut self.b1_scratch,
                cluster_id,
                &cluster.centroid,
            )?;

            return Ok(ClusterDecision::MergedInto {
                cluster_id,
                cosine,
                entity_overlap: overlap,
            });
        }

        let cluster_id = self.next_cluster_id;
        ensure_index_capacity(&self.index)?;

        let centroid = input.embedding;
        add_index(
            &self.index,
            self.config.quantization,
            &mut self.i8_scratch,
            &mut self.b1_scratch,
            cluster_id,
            &centroid,
        )?;

        let mut entities = Vec::with_capacity(input.entities.len());
        add_entities(&mut entities, &input.entities);
        let anchor_time = input.article.published_at;
        self.clusters.insert(
            cluster_id,
            ClusterState {
                cluster_id,
                articles: vec![input.article],
                anchor_time,
                last_material_update_at: anchor_time,
                centroid,
                entities,
                geo_scope: input.geo_scope,
                wire_collapsed_count: input.wire_collapsed_count,
            },
        );
        self.next_cluster_id += 1;

        Ok(ClusterDecision::NewCluster { cluster_id })
    }

    /// Evicts stale clusters whose `last_material_update_at < min_timestamp` from both
    /// the Rust cluster map and the `usearch` HNSW index.
    pub fn evict_older_than(&mut self, min_timestamp: i64) -> Result<usize, ClusterError> {
        let mut stale: Vec<u64> = self
            .clusters
            .values()
            .filter(|cluster| cluster.last_material_update_at < min_timestamp)
            .map(|cluster| cluster.cluster_id)
            .collect();
        stale.sort_unstable();

        let mut removed = 0usize;
        for cluster_id in stale {
            if self.clusters.remove(&cluster_id).is_some() {
                self.index.remove(cluster_id).map_err(index_error)?;
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Exports active clusters as deterministic `EventCluster` contracts (sorted by id),
    /// collapsing sister outlets via the ownership graph.
    pub fn export_clusters(
        &self,
        sources: &SourceRegistry,
        ownership: &OwnershipGraph,
    ) -> Result<Vec<EventCluster>, ClusterError> {
        let mut ordered: Vec<&ClusterState> = self.clusters.values().collect();
        ordered.sort_unstable_by_key(|cluster| cluster.cluster_id);

        let mut exported = Vec::with_capacity(ordered.len());
        for cluster in ordered {
            let source_ids: Vec<&str> = cluster
                .articles
                .iter()
                .map(|article| article.source_id.as_str())
                .collect();
            let collapsed = ownership.collapse_sources(&source_ids, sources)?;
            exported.push(EventCluster {
                cluster_id: cluster.cluster_id,
                articles: cluster.articles.clone(),
                wire_collapsed_count: cluster.wire_collapsed_count,
                parent_groups: collapsed.parent_groups,
                outlet_types: collapsed.outlet_types,
                geo_scope: cluster.geo_scope.clone(),
                entities: cluster.entities.clone(),
                centroid_vec: cluster.centroid.clone(),
                last_material_update_at: cluster.last_material_update_at,
            });
        }
        Ok(exported)
    }
}

#[inline]
fn index_error(err: impl fmt::Display) -> ClusterError {
    ClusterError::Index(err.to_string())
}

fn normalize_in_place(vector: &mut [f32]) -> Result<(), ClusterError> {
    let mut sum_sq = 0.0f64;
    for &value in vector.iter() {
        if !value.is_finite() {
            return Err(ClusterError::EmptyEmbedding);
        }
        let widened = f64::from(value);
        sum_sq += widened * widened;
    }
    let norm = sum_sq.sqrt();
    if !norm.is_finite() || norm <= f64::EPSILON {
        return Err(ClusterError::EmptyEmbedding);
    }
    let inv_norm = (1.0 / norm) as f32;
    for value in vector.iter_mut() {
        *value *= inv_norm;
    }
    Ok(())
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

fn entity_overlap(article_entities: &[String], cluster_entities: &[String]) -> usize {
    let mut count = 0usize;
    for (idx, entity) in article_entities.iter().enumerate() {
        let entity = entity.trim();
        if entity.is_empty() {
            continue;
        }
        let duplicate = article_entities[..idx]
            .iter()
            .any(|previous| previous.trim().eq_ignore_ascii_case(entity));
        if duplicate {
            continue;
        }
        if cluster_entities
            .iter()
            .any(|existing| existing.trim().eq_ignore_ascii_case(entity))
        {
            count += 1;
        }
    }
    count
}

fn add_entities(target: &mut Vec<String>, incoming: &[String]) {
    for entity in incoming {
        let trimmed = entity.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !target
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(trimmed))
        {
            target.push(trimmed.to_string());
        }
    }
}

fn merge_geo_scope(target: &mut GeoScope, incoming: GeoScope) {
    target.geo_mask |= incoming.geo_mask;
    if target.primary_region.is_empty() && !incoming.primary_region.is_empty() {
        target.primary_region = incoming.primary_region;
    }
    for region_id in incoming.region_ids {
        if !target.region_ids.contains(&region_id) {
            target.region_ids.push(region_id);
        }
    }
}

fn ensure_index_capacity(index: &Index) -> Result<(), ClusterError> {
    if index.size() >= index.capacity() {
        let next = index
            .capacity()
            .max(INITIAL_INDEX_CAPACITY)
            .saturating_mul(2);
        index.reserve(next).map_err(index_error)?;
    }
    Ok(())
}

/// Symmetric max-abs quantization so 1024-d unit vectors utilize the full `[-127, 127]` range
/// (scale-invariant under cosine similarity).
fn quantize_i8(vector: &[f32], out: &mut Vec<i8>) {
    out.clear();
    out.reserve(vector.len());
    let max_abs = vector
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    if max_abs <= f32::EPSILON {
        out.resize(vector.len(), 0);
        return;
    }
    let inv_scale = 127.0 / max_abs;
    out.extend(vector.iter().map(|&value| {
        let scaled = (value * inv_scale).round().clamp(-127.0, 127.0);
        scaled as i8
    }));
}

fn pack_b1(vector: &[f32], out: &mut Vec<u8>) {
    let bytes = vector.len().div_ceil(8);
    out.clear();
    out.resize(bytes, 0);
    for (idx, &value) in vector.iter().enumerate() {
        if value >= 0.0 {
            out[idx / 8] |= 1 << (idx % 8);
        }
    }
}

fn add_index(
    index: &Index,
    quantization: IndexQuantization,
    i8_scratch: &mut Vec<i8>,
    b1_scratch: &mut Vec<u8>,
    key: u64,
    vector: &[f32],
) -> Result<(), ClusterError> {
    match quantization {
        IndexQuantization::I8 => {
            quantize_i8(vector, i8_scratch);
            index.add::<i8>(key, i8_scratch).map_err(index_error)
        }
        IndexQuantization::Binary1Bit => {
            pack_b1(vector, b1_scratch);
            index
                .add::<b1x8>(key, b1x8::from_u8s(b1_scratch))
                .map_err(index_error)
        }
    }
}

fn search_index(
    index: &Index,
    quantization: IndexQuantization,
    i8_scratch: &mut Vec<i8>,
    b1_scratch: &mut Vec<u8>,
    query: &[f32],
    top_k: usize,
) -> Result<Vec<u64>, ClusterError> {
    let count = top_k.min(index.size());
    if count == 0 {
        return Ok(Vec::new());
    }
    let matches = match quantization {
        IndexQuantization::I8 => {
            quantize_i8(query, i8_scratch);
            index.search::<i8>(i8_scratch, count).map_err(index_error)?
        }
        IndexQuantization::Binary1Bit => {
            pack_b1(query, b1_scratch);
            index
                .search::<b1x8>(b1x8::from_u8s(b1_scratch), count)
                .map_err(index_error)?
        }
    };
    Ok(matches.keys)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCES_YAML: &str = include_str!("../../../registries/sources.yaml");
    const OWNERSHIP_JSON: &str = include_str!("../../../registries/ownership_graph.json");

    fn registry() -> SourceRegistry {
        SourceRegistry::from_yaml_str(SOURCES_YAML).expect("public source registry must load")
    }

    fn graph() -> OwnershipGraph {
        OwnershipGraph::from_json_str(OWNERSHIP_JSON).expect("public ownership graph must load")
    }

    fn article(id: u64, source_id: &str, published_at: i64) -> RawArticle {
        let url = format!("https://example.com/{id}");
        RawArticle {
            article_id: id,
            source_id: source_id.to_string(),
            url: url.clone(),
            lang: "en".to_string(),
            published_at,
            title: format!("Headline {id}"),
            body_text: format!("Reported facts for event {id}."),
            citations: vec![url],
        }
    }

    fn geo(primary: &str, region_ids: &[&str], mask: u64) -> GeoScope {
        GeoScope {
            primary_region: primary.to_string(),
            region_ids: region_ids.iter().map(|s| (*s).to_string()).collect(),
            geo_mask: mask,
        }
    }

    fn input(
        id: u64,
        published_at: i64,
        embedding: Vec<f32>,
        entities: &[&str],
    ) -> ClusterArticleInput {
        ClusterArticleInput {
            article: article(id, "the_hindu_national", published_at),
            embedding,
            entities: entities.iter().map(|s| (*s).to_string()).collect(),
            geo_scope: geo("IN", &["IN"], 0b1),
            wire_collapsed_count: 0,
        }
    }

    fn normalize(mut vector: Vec<f32>) -> Vec<f32> {
        normalize_in_place(&mut vector).expect("vector normalizes");
        vector
    }

    fn dense_vec(seed: u64, dims: usize) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        normalize(
            (0..dims)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let unit = ((state >> 33) as u32) as f32 / (1u32 << 31) as f32;
                    unit * 2.0 - 1.0
                })
                .collect(),
        )
    }

    fn near_variant(base: &[f32], seed: u64, noise: f32) -> Vec<f32> {
        let noise_vec = dense_vec(seed, base.len());
        normalize(
            base.iter()
                .zip(noise_vec.iter())
                .map(|(&b, &n)| b + noise * n)
                .collect(),
        )
    }

    fn two_dim_at_cosine(cosine: f32, dims: usize) -> Vec<f32> {
        let mut vector = vec![0.0f32; dims];
        vector[0] = cosine;
        vector[1] = (1.0 - cosine * cosine).sqrt();
        vector
    }

    #[test]
    fn high_similarity_merges_with_zero_shared_entities() {
        let config = ClusterConfig {
            dims: 16,
            ..ClusterConfig::default()
        };
        let mut clusterer = EventClusterer::new(config).expect("clusterer builds");

        let base = dense_vec(7, 16);
        let first = clusterer
            .ingest(input(1, 1_000, base.clone(), &["EntityA"]))
            .expect("first ingest");
        assert_eq!(first, ClusterDecision::NewCluster { cluster_id: 1 });

        let variant = near_variant(&base, 99, 0.05);
        let second = clusterer
            .ingest(input(2, 1_500, variant, &["EntityB"]))
            .expect("second ingest");
        match second {
            ClusterDecision::MergedInto {
                cluster_id,
                cosine,
                entity_overlap,
            } => {
                assert_eq!(cluster_id, 1);
                assert!(cosine >= DEFAULT_CLUSTER_COSINE_HIGH, "cos={cosine}");
                assert_eq!(entity_overlap, 0);
            }
            other => panic!("expected merge, got {other:?}"),
        }
        assert_eq!(clusterer.cluster_count(), 1);
        let cluster = clusterer.get_cluster(1).expect("cluster exists");
        assert_eq!(cluster.articles.len(), 2);
        assert_eq!(cluster.entities, vec!["EntityA", "EntityB"]);
    }

    #[test]
    fn guarded_band_requires_entity_overlap() {
        let config = ClusterConfig {
            dims: 4,
            ..ClusterConfig::default()
        };
        let mut clusterer = EventClusterer::new(config).expect("clusterer builds");

        let base = vec![1.0, 0.0, 0.0, 0.0];
        let guarded = two_dim_at_cosine(0.83, 4);
        assert!(
            clusterer
                .ingest(input(1, 1_000, base.clone(), &["Assam", "Flood"]))
                .is_ok_and(|decision| decision == ClusterDecision::NewCluster { cluster_id: 1 })
        );

        // Same vector with one shared entity merges inside the guarded band.
        match clusterer
            .ingest(input(2, 1_100, guarded.clone(), &["Assam"]))
            .expect("guarded merge")
        {
            ClusterDecision::MergedInto {
                cluster_id,
                cosine,
                entity_overlap,
            } => {
                assert_eq!(cluster_id, 1);
                assert!((0.80..0.86).contains(&cosine), "cosine={cosine}");
                assert_eq!(entity_overlap, 1);
            }
            other => panic!("expected guarded merge, got {other:?}"),
        }
        assert_eq!(clusterer.cluster_count(), 1);

        // No shared entity in the guarded band must create a separate flood cluster.
        let mut reject_clusterer = EventClusterer::new(ClusterConfig {
            dims: 4,
            ..ClusterConfig::default()
        })
        .expect("clusterer builds");
        assert_eq!(
            reject_clusterer
                .ingest(input(10, 1_000, base, &["Assam", "Flood"]))
                .expect("base"),
            ClusterDecision::NewCluster { cluster_id: 1 }
        );
        assert_eq!(
            reject_clusterer
                .ingest(input(11, 1_100, guarded, &["Kerala"]))
                .expect("guarded reject"),
            ClusterDecision::NewCluster { cluster_id: 2 }
        );
        assert_eq!(reject_clusterer.cluster_count(), 2);
    }

    #[test]
    fn temporal_window_rejects_articles_more_than_36h_apart() {
        let config = ClusterConfig {
            dims: 8,
            ..ClusterConfig::default()
        };
        let mut clusterer = EventClusterer::new(config).expect("clusterer builds");

        let vector = normalize(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            clusterer
                .ingest(input(1, 1_000, vector.clone(), &[]))
                .expect("first"),
            ClusterDecision::NewCluster { cluster_id: 1 }
        );

        // Exactly 36h apart still merges.
        assert!(matches!(
            clusterer
                .ingest(input(2, 1_000 + DEFAULT_CLUSTER_WINDOW_SECS, vector.clone(), &[]))
                .expect("boundary"),
            ClusterDecision::MergedInto { cluster_id: 1, .. }
        ));

        // 37h from the cluster anchor exceeds the 36h window.
        let outside = 1_000 + 37 * 3600;
        assert_eq!(
            clusterer
                .ingest(input(3, outside, vector, &[]))
                .expect("outside"),
            ClusterDecision::NewCluster { cluster_id: 2 }
        );
        assert_eq!(clusterer.cluster_count(), 2);
    }

    #[test]
    fn evicts_stale_clusters_from_map_and_index() {
        let config = ClusterConfig {
            dims: 8,
            ..ClusterConfig::default()
        };
        let mut clusterer = EventClusterer::new(config).expect("clusterer builds");

        let vector = normalize(vec![0.5; 8]);
        assert_eq!(
            clusterer
                .ingest(input(1, 1_000, vector.clone(), &[]))
                .expect("first"),
            ClusterDecision::NewCluster { cluster_id: 1 }
        );
        let later = 1_000 + 40 * 3600;
        assert_eq!(
            clusterer
                .ingest(input(2, later, vector.clone(), &[]))
                .expect("second"),
            ClusterDecision::NewCluster { cluster_id: 2 }
        );
        assert_eq!(clusterer.cluster_count(), 2);
        assert_eq!(clusterer.index.size(), 2);

        let removed = clusterer.evict_older_than(later).expect("evict");
        assert_eq!(removed, 1);
        assert_eq!(clusterer.cluster_count(), 1);
        assert!(clusterer.get_cluster(1).is_none());
        assert!(clusterer.get_cluster(2).is_some());
        assert_eq!(clusterer.index.size(), 1);
        assert!(!clusterer.index.contains(1));
        assert!(clusterer.index.contains(2));

        // An identical vector in the evicted cluster's time range must spawn a fresh cluster.
        let decision = clusterer
            .ingest(input(3, 1_100, vector, &[]))
            .expect("post-evict ingest");
        assert_eq!(decision, ClusterDecision::NewCluster { cluster_id: 3 });
        assert_eq!(clusterer.cluster_count(), 2);
    }

    #[test]
    fn merges_and_recalls_multi_cluster_corpus_in_i8_mode() {
        run_multi_cluster_corpus(IndexQuantization::I8);
    }

    #[test]
    fn merges_and_recalls_multi_cluster_corpus_in_binary_mode() {
        run_multi_cluster_corpus(IndexQuantization::Binary1Bit);
    }

    fn run_multi_cluster_corpus(quantization: IndexQuantization) {
        let dims = 128;
        let cluster_total = 8usize;
        let variants_per_cluster = 4usize;
        let config = ClusterConfig {
            dims,
            top_k: 4,
            quantization,
            ..ClusterConfig::default()
        };
        let mut clusterer = EventClusterer::new(config).expect("clusterer builds");

        let centroids: Vec<Vec<f32>> = (0..cluster_total)
            .map(|cluster_idx| dense_vec(1_000 + cluster_idx as u64, dims))
            .collect();

        let mut expected_clusters = vec![0u64; cluster_total];
        let mut article_id = 1u64;
        let mut timestamp = 10_000i64;
        for cluster_idx in 0..cluster_total {
            let base = &centroids[cluster_idx];
            for variant in 0..variants_per_cluster {
                let embedding = if variant == 0 {
                    base.clone()
                } else {
                    near_variant(base, 50_000 + (cluster_idx * 10 + variant) as u64, 0.08)
                };
                let decision = clusterer
                    .ingest(input(
                        article_id,
                        timestamp,
                        embedding,
                        &[&format!("Entity{cluster_idx}")],
                    ))
                    .expect("ingest succeeds");
                match decision {
                    ClusterDecision::NewCluster { cluster_id } => {
                        if variant == 0 {
                            expected_clusters[cluster_idx] = cluster_id;
                        } else {
                            panic!(
                                "variant {variant} of cluster {cluster_idx} spawned new cluster {cluster_id}"
                            );
                        }
                    }
                    ClusterDecision::MergedInto { cluster_id, .. } => {
                        assert!(variant > 0);
                        assert_eq!(cluster_id, expected_clusters[cluster_idx]);
                    }
                }
                article_id += 1;
                timestamp += 60;
            }
        }

        assert_eq!(clusterer.cluster_count(), cluster_total);
        assert_eq!(clusterer.index.size(), cluster_total);
        for &expected_id in &expected_clusters {
            let cluster = clusterer
                .get_cluster(expected_id)
                .expect("cluster exists");
            assert_eq!(cluster.articles.len(), variants_per_cluster);
            assert_eq!(cluster.entities.len(), 1);
        }
    }

    #[test]
    fn export_clusters_collapses_sister_outlets_using_public_registries() {
        let reg = registry();
        let ownership = graph();
        let config = ClusterConfig {
            dims: 8,
            ..ClusterConfig::default()
        };
        let mut clusterer = EventClusterer::new(config).expect("clusterer builds");

        let vector = normalize(vec![0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]);

        let mut first = input(1, 1_000, vector.clone(), &["Karnataka"]);
        first.article.source_id = "the_hindu_national".to_string();
        first.geo_scope = geo("IN-KA-BLR", &["IN-KA-BLR", "IN"], 0b11);
        first.wire_collapsed_count = 2;
        assert_eq!(
            clusterer.ingest(first).expect("first"),
            ClusterDecision::NewCluster { cluster_id: 1 }
        );

        let mut second = input(2, 1_200, vector.clone(), &["Bengaluru"]);
        second.article.source_id = "the_hindu_blr".to_string();
        second.geo_scope = geo("IN-KA-BLR", &["IN-KA-BLR"], 0b100);
        second.wire_collapsed_count = 3;
        assert!(matches!(
            clusterer.ingest(second).expect("second"),
            ClusterDecision::MergedInto { cluster_id: 1, .. }
        ));

        let exported = clusterer
            .export_clusters(&reg, &ownership)
            .expect("export succeeds");
        assert_eq!(exported.len(), 1);
        let cluster = &exported[0];
        assert_eq!(cluster.cluster_id, 1);
        assert_eq!(cluster.articles.len(), 2);
        assert_eq!(cluster.wire_collapsed_count, 5);
        assert_eq!(cluster.parent_groups, vec!["grp_hindu"]);
        assert_eq!(
            cluster.outlet_types,
            vec![openscroll_core::scoring::OutletType::RegionalLocal]
        );
        assert_eq!(cluster.geo_scope.primary_region, "IN-KA-BLR");
        assert_eq!(cluster.geo_scope.region_ids, vec!["IN-KA-BLR", "IN"]);
        assert_eq!(cluster.geo_scope.geo_mask, 0b111);
        assert_eq!(cluster.entities, vec!["Karnataka", "Bengaluru"]);
        assert_eq!(cluster.last_material_update_at, 1_200);
        assert_eq!(cluster.centroid_vec.len(), 8);
    }

    #[test]
    fn rejects_invalid_embeddings_and_configs() {
        let empty_config = ClusterConfig {
            dims: 0,
            ..ClusterConfig::default()
        };
        assert_eq!(
            EventClusterer::new(empty_config).err(),
            Some(ClusterError::EmptyEmbedding)
        );

        let config = ClusterConfig {
            dims: 4,
            ..ClusterConfig::default()
        };
        let mut clusterer = EventClusterer::new(config).expect("clusterer builds");

        let empty = clusterer
            .ingest(input(1, 1_000, Vec::new(), &[]))
            .unwrap_err();
        assert_eq!(empty, ClusterError::EmptyEmbedding);

        let wrong = clusterer
            .ingest(input(1, 1_000, vec![1.0, 0.0], &[]))
            .unwrap_err();
        assert_eq!(
            wrong,
            ClusterError::InvalidDimensions {
                expected: 4,
                actual: 2
            }
        );

        let zero = clusterer
            .ingest(input(1, 1_000, vec![0.0; 4], &[]))
            .unwrap_err();
        assert_eq!(zero, ClusterError::EmptyEmbedding);

        let nan = clusterer
            .ingest(input(1, 1_000, vec![f32::NAN, 1.0, 0.0, 0.0], &[]))
            .unwrap_err();
        assert_eq!(nan, ClusterError::EmptyEmbedding);

        assert_eq!(
            ClusterError::InvalidDimensions {
                expected: 4,
                actual: 2
            }
            .to_string(),
            "invalid embedding dimensions: expected 4, got 2"
        );
        let boxed: Box<dyn std::error::Error> =
            Box::new(ClusterError::Registry(RegistryError::UnknownSource("x".to_string())));
        assert!(boxed.to_string().contains("unknown source id: x"));
    }
}
