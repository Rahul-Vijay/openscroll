//! End-to-end Stage 01 deterministic ingestion & multilingual clustering pipeline:
//!
//! `RawArticle` -> MinHash LSH wire dedup -> Geo + NER extraction -> Embedding ->
//! `usearch` HNSW event clustering (`Δt ≤ 36h`, `cos ≥ 0.86` or `cos ≥ 0.80 ∧ |E_a ∩ E_c| ≥ 1`) ->
//! Parent media-group ownership collapse -> Multi-day `StorylineTracker`.

use std::collections::{HashMap, HashSet};
use std::fmt;

use openscroll_core::contracts::{EventCluster, GeoScope, RawArticle};
use openscroll_core::geo::GeoNormalizer;
use openscroll_core::masker::EntityMasker;
use openscroll_core::ner::EntityExtractor;
use openscroll_core::registry::{OwnershipGraph, RegistryError, SourceRegistry};
use openscroll_core::scoring::{OutletType, VerificationTier};
use openscroll_core::storyline::{
    Storyline, StorylineConfig, StorylineInput, StorylineLinkDecision, StorylineTracker,
};

use crate::cluster::{
    ClusterArticleInput, ClusterConfig, ClusterDecision, ClusterError, EventClusterer,
};
use crate::dedup::{DedupDecision, WireDedupIndex, WireDoc};
use crate::embed::{EmbedError, TextEmbedder, prepare_article_text};

const DEFAULT_EMBED_MAX_CHARS: usize = 1024;

/// Errors returned by [`Stage01Pipeline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineError {
    Registry(RegistryError),
    Embed(EmbedError),
    Cluster(ClusterError),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Registry(err) => write!(f, "pipeline registry error: {err}"),
            Self::Embed(err) => write!(f, "pipeline embedding error: {err}"),
            Self::Cluster(err) => write!(f, "pipeline clustering error: {err}"),
        }
    }
}

impl std::error::Error for PipelineError {}

impl From<RegistryError> for PipelineError {
    fn from(err: RegistryError) -> Self {
        Self::Registry(err)
    }
}

impl From<EmbedError> for PipelineError {
    fn from(err: EmbedError) -> Self {
        Self::Embed(err)
    }
}

impl From<ClusterError> for PipelineError {
    fn from(err: ClusterError) -> Self {
        Self::Cluster(err)
    }
}

/// Per-article outcome emitted by [`Stage01Pipeline::ingest_article`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stage01ArticleOutcome {
    /// Collapsed as a syndicated wire duplicate before embedding or HNSW indexing.
    CollapsedWireCopy {
        wire_group_id: u64,
        canonical_article_id: u64,
        cluster_id: Option<u64>,
        jaccard: f32,
    },
    /// Embedded, entity-extracted, and clustered into a Stage 01 event cluster.
    Clustered {
        wire_group_id: u64,
        decision: ClusterDecision,
        entity_count: usize,
        geo_mask: u64,
    },
}

/// End-to-end Stage 01 pipeline combining wire dedup, multilingual NER/geo,
/// embeddings, `usearch` HNSW clustering, ownership collapse, and storyline linking.
pub struct Stage01Pipeline<E: TextEmbedder> {
    sources: SourceRegistry,
    ownership: OwnershipGraph,
    geo: GeoNormalizer,
    ner: EntityExtractor,
    embedder: E,
    wire_dedup: WireDedupIndex,
    clusterer: EventClusterer,
    storylines: StorylineTracker,
    wire_group_to_cluster: HashMap<u64, u64>,
    linked_clusters: HashSet<u64>,
}

impl<E: TextEmbedder> Stage01Pipeline<E> {
    /// Constructs a validated Stage 01 pipeline from loaded registries and an embedder.
    pub fn new(
        sources: SourceRegistry,
        ownership: OwnershipGraph,
        geo: GeoNormalizer,
        masker: EntityMasker,
        embedder: E,
        cluster_config: ClusterConfig,
        storyline_config: StorylineConfig,
    ) -> Result<Self, PipelineError> {
        ownership.validate_sources(&sources)?;
        let clusterer = EventClusterer::new(cluster_config)?;
        let ner = EntityExtractor::new(Some(geo.clone()), Some(masker));
        Ok(Self {
            sources,
            ownership,
            geo,
            ner,
            embedder,
            wire_dedup: WireDedupIndex::default(),
            clusterer,
            storylines: StorylineTracker::new(storyline_config),
            wire_group_to_cluster: HashMap::new(),
            linked_clusters: HashSet::new(),
        })
    }

    /// Processes a single `RawArticle` through wire dedup, geo/NER extraction,
    /// embedding, and HNSW clustering.
    pub fn ingest_article(
        &mut self,
        article: RawArticle,
    ) -> Result<Stage01ArticleOutcome, PipelineError> {
        let source = self
            .sources
            .get(&article.source_id)
            .ok_or_else(|| RegistryError::UnknownSource(article.source_id.clone()))?;
        let parent_group = source.parent_group.clone();
        let source_region = source.region_id.clone();
        let is_official_primary = source.outlet_type == OutletType::OfficialPrimary;

        let prepared = prepare_article_text(
            &article.title,
            &article.body_text,
            DEFAULT_EMBED_MAX_CHARS,
        );
        let wire_doc = WireDoc::from_text(
            article.article_id,
            article.source_id.as_str(),
            parent_group.as_str(),
            article.published_at,
            &prepared,
        );

        let wire_group_id = match self.wire_dedup.insert(wire_doc) {
            DedupDecision::NewCanonical { group_id } => group_id,
            DedupDecision::CollapsedWireCopy {
                group_id,
                canonical_article_id,
                jaccard,
            } => {
                let cluster_id = self.wire_group_to_cluster.get(&group_id).copied();
                if let Some(cid) = cluster_id {
                    self.clusterer.record_wire_collapse(cid, 1);
                }
                return Ok(Stage01ArticleOutcome::CollapsedWireCopy {
                    wire_group_id: group_id,
                    canonical_article_id,
                    cluster_id,
                    jaccard,
                });
            }
        };

        let title_geo = self.geo.extract(&article.title);
        let geo_extraction = self.geo.extract(&prepared);
        let geo_scope = if is_official_primary && title_geo.primary_region.is_none() {
            // Nationwide official circulars/advisories whose headline names no specific
            // state or city must stay at the regulator's registered national scope even if
            // body tables or annexures list regional office addresses.
            GeoScope {
                primary_region: source_region.clone(),
                region_ids: vec![source_region.clone()],
                geo_mask: self.geo.region_mask(&source_region).unwrap_or(0),
            }
        } else if geo_extraction.region_ids.is_empty() {
            GeoScope {
                primary_region: source_region.clone(),
                region_ids: vec![source_region.clone()],
                geo_mask: self.geo.region_mask(&source_region).unwrap_or(0),
            }
        } else {
            GeoScope {
                primary_region: geo_extraction
                    .primary_region
                    .unwrap_or_else(|| source_region.clone()),
                region_ids: geo_extraction.region_ids,
                geo_mask: geo_extraction.geo_mask,
            }
        };

        let entities = self.ner.extract_article(&article.title, &article.body_text);
        let entity_count = entities.len();
        let geo_mask = geo_scope.geo_mask;
        let embedding = self.embedder.embed_one(&prepared)?;

        let decision = self.clusterer.ingest(ClusterArticleInput {
            article,
            embedding,
            entities,
            geo_scope,
            wire_collapsed_count: 0,
        })?;

        let cluster_id = match decision {
            ClusterDecision::NewCluster { cluster_id }
            | ClusterDecision::MergedInto { cluster_id, .. } => cluster_id,
        };
        self.wire_group_to_cluster.insert(wire_group_id, cluster_id);

        Ok(Stage01ArticleOutcome::Clustered {
            wire_group_id,
            decision,
            entity_count,
            geo_mask,
        })
    }

    /// Exports active clusters with sister outlets collapsed into parent media groups.
    pub fn export_clusters(&self) -> Result<Vec<EventCluster>, PipelineError> {
        Ok(self
            .clusterer
            .export_clusters(&self.sources, &self.ownership)?)
    }

    /// Links any unlinked exported clusters into the multi-day [`StorylineTracker`].
    pub fn sync_storylines(
        &mut self,
    ) -> Result<Vec<(u64, StorylineLinkDecision)>, PipelineError> {
        let clusters = self.export_clusters()?;
        let mut decisions = Vec::new();
        for cluster in clusters {
            if !self.linked_clusters.insert(cluster.cluster_id) {
                continue;
            }
            let headline = cluster
                .articles
                .first()
                .map(|article| article.title.clone())
                .unwrap_or_default();
            let tier = provisional_verification_tier(&cluster);
            let input = StorylineInput::from_cluster(&cluster, headline, tier);
            let decision = self.storylines.link_cluster(input);
            decisions.push((cluster.cluster_id, decision));
        }
        Ok(decisions)
    }

    /// Evicts stale wire-dedup groups, HNSW clusters, and inactive storylines.
    /// Returns `(evicted_wire_groups, evicted_clusters, evicted_storylines)`.
    pub fn evict_before(
        &mut self,
        wire_cluster_cutoff: i64,
        storyline_cutoff: i64,
    ) -> Result<(usize, usize, usize), PipelineError> {
        let evicted_wire = self.wire_dedup.evict_older_than(wire_cluster_cutoff);
        let evicted_clusters = self.clusterer.evict_older_than(wire_cluster_cutoff)?;
        self.wire_group_to_cluster.retain(|&gid, &mut cid| {
            self.wire_dedup.group(gid).is_some() && self.clusterer.get_cluster(cid).is_some()
        });
        let evicted_storylines = self.storylines.evict_inactive_before(storyline_cutoff);
        Ok((evicted_wire, evicted_clusters, evicted_storylines))
    }

    /// Read-only access to the validated source registry.
    #[inline]
    pub fn sources(&self) -> &SourceRegistry {
        &self.sources
    }

    /// Read-only access to the validated ownership graph.
    #[inline]
    pub fn ownership(&self) -> &OwnershipGraph {
        &self.ownership
    }

    /// Read-only access to the multilingual geographic normalizer.
    #[inline]
    pub fn geo(&self) -> &GeoNormalizer {
        &self.geo
    }

    /// Read-only access to the configured text embedder.
    #[inline]
    pub fn embedder(&self) -> &E {
        &self.embedder
    }

    #[inline]
    pub fn cluster_count(&self) -> usize {
        self.clusterer.cluster_count()
    }

    #[inline]
    pub fn storylines(&self) -> Vec<&Storyline> {
        self.storylines.storylines()
    }

    #[inline]
    pub fn storyline_tracker(&self) -> &StorylineTracker {
        &self.storylines
    }
}

fn provisional_verification_tier(cluster: &EventCluster) -> VerificationTier {
    if cluster.parent_groups.len() >= 2
        || cluster.outlet_types.contains(&OutletType::OfficialPrimary)
    {
        VerificationTier::Verified
    } else {
        VerificationTier::Developing
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::IndexQuantization;
    use crate::embed::HashProjectionEmbedder;

    const SOURCES_YAML: &str = include_str!("../../../registries/sources.yaml");
    const OWNERSHIP_JSON: &str = include_str!("../../../registries/ownership_graph.json");
    const GEO_JSON: &str = include_str!("../../../registries/geo_aliases.json");
    const MASK_JSON: &str = include_str!("../../../registries/entity_mask_dict.json");

    fn build_pipeline() -> Stage01Pipeline<HashProjectionEmbedder> {
        let sources = SourceRegistry::from_yaml_str(SOURCES_YAML).expect("sources");
        let ownership = OwnershipGraph::from_json_str(OWNERSHIP_JSON).expect("ownership");
        let geo = GeoNormalizer::from_json_str(GEO_JSON).expect("geo");
        let masker = EntityMasker::from_json_str(MASK_JSON).expect("masker");
        let embedder = HashProjectionEmbedder::default();
        let cluster_config = ClusterConfig {
            quantization: IndexQuantization::I8,
            ..ClusterConfig::default()
        };
        let storyline_config = StorylineConfig {
            cosine_threshold: 0.65,
            ..StorylineConfig::default()
        };
        Stage01Pipeline::new(
            sources,
            ownership,
            geo,
            masker,
            embedder,
            cluster_config,
            storyline_config,
        )
        .expect("pipeline initializes")
    }

    fn make_article(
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

    #[test]
    fn collapses_wire_copies_sister_outlets_separates_regions_and_links_multiday_storyline() {
        let mut pipeline = build_pipeline();
        let t0 = 1_766_000_000;

        // 1. RBI Day 1 primary circular + syndicated copy on another outlet.
        let rbi_body = "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00 percent on Monday, lowering floating home loan EMIs and prompting commercial banks to revise fixed deposit yields nationwide.";
        let rbi_a = make_article(
            "rbi_press",
            "https://rbi.org.in/press/mpc-cut",
            t0,
            "RBI cuts repo rate by 25 bps to 6.00%",
            rbi_body,
        );
        let rbi_wire_copy = make_article(
            "indian_express_india",
            "https://indianexpress.com/rbi-mpc-wire",
            t0 + 300,
            "RBI cuts repo rate by 25 bps to 6.00%",
            "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00 percent today, lowering floating home loan EMIs and prompting commercial banks to revise fixed deposit yields nationwide.",
        );

        let out_a = pipeline.ingest_article(rbi_a).expect("rbi a");
        let rbi_cluster_id = match out_a {
            Stage01ArticleOutcome::Clustered {
                decision: ClusterDecision::NewCluster { cluster_id },
                ..
            } => cluster_id,
            other => panic!("expected new RBI cluster, got {other:?}"),
        };

        let out_copy = pipeline.ingest_article(rbi_wire_copy).expect("rbi wire");
        match out_copy {
            Stage01ArticleOutcome::CollapsedWireCopy {
                cluster_id,
                jaccard,
                ..
            } => {
                assert_eq!(cluster_id, Some(rbi_cluster_id));
                assert!(jaccard >= 0.72);
            }
            other => panic!("expected collapsed wire copy, got {other:?}"),
        }

        // 2. Sister outlets (The Hindu National + The Hindu Bengaluru) cover the same Bengaluru
        //    metro expansion -> must cluster together and collapse into ONE `grp_hindu` voice.
        let blr_a = make_article(
            "the_hindu_national",
            "https://thehindu.com/national/blr-metro-phase-3",
            t0 + 600,
            "BMRCL opens Whitefield Purple Line extension in Bengaluru",
            "Bengaluru Metro Rail Corporation BMRCL began morning train operations along the Whitefield Purple Line extension in Bengaluru, cutting peak commuter travel times across Indiranagar.",
        );
        let blr_b = make_article(
            "the_hindu_blr",
            "https://thehindu.com/blr/purple-line-whitefield",
            t0 + 900,
            "BMRCL opens Whitefield Purple Line extension in Bengaluru for commuters",
            "Bengaluru Metro Rail Corporation BMRCL launched regular train services along the Whitefield Purple Line extension in Bengaluru, easing peak commuter queues near Indiranagar.",
        );

        let blr_cluster_id = match pipeline.ingest_article(blr_a).expect("blr a") {
            Stage01ArticleOutcome::Clustered {
                decision: ClusterDecision::NewCluster { cluster_id },
                ..
            } => cluster_id,
            other => panic!("expected new Bengaluru cluster, got {other:?}"),
        };
        assert_ne!(blr_cluster_id, rbi_cluster_id);

        match pipeline.ingest_article(blr_b).expect("blr b") {
            Stage01ArticleOutcome::Clustered {
                decision: ClusterDecision::MergedInto { cluster_id, .. },
                ..
            } => assert_eq!(cluster_id, blr_cluster_id),
            other => panic!("expected sister outlet merge into Bengaluru cluster, got {other:?}"),
        }

        // 3. Separate Assam flood story must stay in its own cluster.
        let assam_flood = make_article(
            "assam_tribune",
            "https://assamtribune.com/guwahati-flood-relief",
            t0 + 1200,
            "Brahmaputra floodwaters inundate Guwahati relief wards in Assam",
            "District disaster teams deployed rescue boats across Guwahati and low-lying Assam districts after continuous monsoon rainfall pushed Brahmaputra river gauges above danger mark.",
        );
        let assam_cluster_id = match pipeline.ingest_article(assam_flood).expect("assam") {
            Stage01ArticleOutcome::Clustered {
                decision: ClusterDecision::NewCluster { cluster_id },
                ..
            } => cluster_id,
            other => panic!("expected separate Assam cluster, got {other:?}"),
        };
        assert_ne!(assam_cluster_id, blr_cluster_id);

        // 4. Day 3 RBI follow-up (48h later > 36h event window -> new EventCluster, but links
        //    into the same multi-day RBI Storyline with new grounded facts + new parent group!).
        let day3 = t0 + 48 * 3600;
        let rbi_followup = make_article(
            "livemint_economy",
            "https://livemint.com/rbi-banks-cut-emi-575",
            day3,
            "Commercial banks trim home loan rates to 5.75% after RBI repo rate cut",
            "Following the Reserve Bank of India Monetary Policy Committee 25 bps repo rate cut to 6.00 percent, commercial banks revised floating home loan EMIs down to 5.75 percent and updated fixed deposit yields.",
        );
        let rbi_followup_cluster = match pipeline.ingest_article(rbi_followup).expect("rbi day3") {
            Stage01ArticleOutcome::Clustered {
                decision: ClusterDecision::NewCluster { cluster_id },
                ..
            } => cluster_id,
            other => panic!("expected new EventCluster after 48h window, got {other:?}"),
        };
        assert_ne!(rbi_followup_cluster, rbi_cluster_id);

        let exported = pipeline.export_clusters().expect("export clusters");
        assert_eq!(exported.len(), 4);

        let rbi_c = exported
            .iter()
            .find(|c| c.cluster_id == rbi_cluster_id)
            .expect("rbi cluster");
        assert_eq!(rbi_c.wire_collapsed_count, 1);
        assert_eq!(rbi_c.parent_groups, vec!["official_rbi"]);

        let blr_c = exported
            .iter()
            .find(|c| c.cluster_id == blr_cluster_id)
            .expect("blr cluster");
        assert_eq!(blr_c.articles.len(), 2);
        assert_eq!(blr_c.parent_groups, vec!["grp_hindu"]);
        assert_eq!(blr_c.outlet_types, vec![OutletType::RegionalLocal]);
        assert!(blr_c.geo_scope.region_ids.contains(&"IN-KA-BLR".to_string()));

        // Sync storylines: RBI Day 1 + RBI Day 3 collapse into ONE multi-day storyline!
        let link_decisions = pipeline.sync_storylines().expect("sync storylines");
        assert_eq!(link_decisions.len(), 4);
        assert_eq!(pipeline.storylines().len(), 3);

        let rbi_followup_decision = link_decisions
            .iter()
            .find(|(cid, _)| *cid == rbi_followup_cluster)
            .expect("followup decision");
        match &rbi_followup_decision.1 {
            StorylineLinkDecision::LinkedToStoryline {
                storyline_id,
                assessment,
                ..
            } => {
                assert!(assessment.is_material);
                assert!(assessment.new_numeric_tokens.contains(&"5.75".to_string()));
                assert!(
                    assessment
                        .new_parent_groups
                        .contains(&"grp_ht_media".to_string())
                );
                let storyline = pipeline
                    .storyline_tracker()
                    .get(*storyline_id)
                    .expect("rbi storyline");
                assert_eq!(storyline.timeline.len(), 2);
                assert_eq!(storyline.last_material_update_at, day3);
            }
            other => panic!("expected RBI follow-up to link into storyline, got {other:?}"),
        }

        // Sliding window eviction clears stale clusters and wire groups cleanly.
        // 4 wire groups preceded day3: rbi_a, blr_a, blr_b (distinct original reports merged in HNSW), assam.
        let (evicted_wire, evicted_clusters, evicted_storylines) = pipeline
            .evict_before(day3, day3 + 1)
            .expect("eviction succeeds");
        assert_eq!(evicted_wire, 4);
        assert_eq!(evicted_clusters, 3);
        assert_eq!(evicted_storylines, 3);
        assert_eq!(pipeline.cluster_count(), 1);
        assert!(pipeline.storylines().is_empty());
    }

    #[test]
    fn official_primary_nationwide_circular_keeps_national_scope_while_titled_state_advisory_stays_regional()
    {
        let mut pipeline = build_pipeline();
        let t0 = 1_766_000_000;

        let circular = make_article(
            "rbi_press",
            "https://rbi.org.in/press/cancels-36-nbfc",
            t0,
            "RBI cancels Certificate of Registration of 36 NBFCs",
            "The Reserve Bank of India cancelled the Certificate of Registration of 36 non-banking financial companies, including registered offices in Kolkata and Mumbai, per the annexure addresses.",
        );
        let circular_cluster_id = match pipeline.ingest_article(circular).expect("circular") {
            Stage01ArticleOutcome::Clustered {
                decision: ClusterDecision::NewCluster { cluster_id },
                ..
            } => cluster_id,
            other => panic!("expected new RBI circular cluster, got {other:?}"),
        };

        let advisory = make_article(
            "rbi_press",
            "https://rbi.org.in/press/flood-relief-assam",
            t0 + 48 * 3600,
            "Official flood relief advisory for Assam",
            "The Reserve Bank of India issued operational relief measures for bank branches and lenders across flood-affected districts of Assam.",
        );
        let advisory_cluster_id = match pipeline.ingest_article(advisory).expect("advisory") {
            Stage01ArticleOutcome::Clustered {
                decision: ClusterDecision::NewCluster { cluster_id },
                ..
            } => cluster_id,
            other => panic!("expected new RBI advisory cluster, got {other:?}"),
        };

        let exported = pipeline.export_clusters().expect("export clusters");
        let circular_cluster = exported
            .iter()
            .find(|cluster| cluster.cluster_id == circular_cluster_id)
            .expect("circular cluster");
        assert_eq!(circular_cluster.geo_scope.primary_region, "IN");
        assert_eq!(
            circular_cluster.geo_scope.region_ids,
            vec!["IN".to_string()]
        );
        let national_bit = pipeline
            .geo()
            .region_bit("IN")
            .expect("IN region bit exists");
        let kolkata_bit = pipeline
            .geo()
            .region_bit("IN-WB-CCU")
            .expect("Kolkata region bit exists");
        assert_ne!(circular_cluster.geo_scope.geo_mask & national_bit, 0);
        assert_eq!(circular_cluster.geo_scope.geo_mask & kolkata_bit, 0);

        let advisory_cluster = exported
            .iter()
            .find(|cluster| cluster.cluster_id == advisory_cluster_id)
            .expect("advisory cluster");
        assert_eq!(advisory_cluster.geo_scope.primary_region, "IN-AS");
    }

    #[test]
    fn rejects_unknown_source_id_before_embedding() {
        let mut pipeline = build_pipeline();
        let unknown = make_article(
            "unvetted_blog",
            "https://blog.example/post",
            1_766_000_000,
            "Unvetted post",
            "Should be rejected against sources.yaml.",
        );
        let err = pipeline.ingest_article(unknown).unwrap_err();
        assert!(matches!(
            err,
            PipelineError::Registry(RegistryError::UnknownSource(_))
        ));
    }
}
