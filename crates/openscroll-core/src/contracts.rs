//! Shared strongly-typed Stage 01–03 pipeline data contracts.

use serde::{Deserialize, Serialize};

use crate::scoring::{ObjectiveScore, OutletType, VerificationTier};

/// Cosine framing divergence threshold at which the UI surfaces "How Outlets Frame This".
pub const FRAMING_DIVERGENCE_THRESHOLD: f32 = 0.28;

/// Raw article ingested from a registered RSS source (Stage 01 input).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawArticle {
    pub article_id: u64,
    pub source_id: String,
    pub url: String,
    pub lang: String,
    pub published_at: i64,
    pub title: String,
    pub body_text: String,
    pub citations: Vec<String>,
}

impl RawArticle {
    /// Deterministic content identity from `(source_id, canonical_url)` using zero-alloc streaming xxh3_64.
    #[inline]
    pub fn compute_id(source_id: &str, canonical_url: &str) -> u64 {
        let mut hasher = xxhash_rust::xxh3::Xxh3::new();
        hasher.update(source_id.as_bytes());
        hasher.update(&[0x00]);
        hasher.update(canonical_url.as_bytes());
        hasher.digest()
    }
}

/// Geographic scope attached to a cluster or story card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoScope {
    pub primary_region: String,
    pub region_ids: Vec<String>,
    pub geo_mask: u64,
}

/// Deduplicated event cluster (Stage 01 output / Stage 02 input).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventCluster {
    pub cluster_id: u64,
    pub articles: Vec<RawArticle>,
    pub wire_collapsed_count: u32,
    pub parent_groups: Vec<String>,
    pub outlet_types: Vec<OutletType>,
    pub geo_scope: GeoScope,
    pub entities: Vec<String>,
    pub centroid_vec: Vec<f32>,
    pub last_material_update_at: i64,
}

/// Flags set by Stage 02 objective scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScoreFlag {
    RumorCapped,
    UnderReportedBoosted,
    EmergencyEligible,
    BreakingHold,
}

/// Stage 02 scored cluster with derived flags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredCluster {
    pub cluster_id: u64,
    pub score: ObjectiveScore,
    pub flags: Vec<ScoreFlag>,
}

impl ScoredCluster {
    /// Builds a scored cluster and derives flags from the objective score plus breaking hold.
    pub fn from_objective(
        cluster_id: u64,
        score: ObjectiveScore,
        breaking_hold: bool,
    ) -> Self {
        let mut flags = Vec::with_capacity(4);
        if score.rumor_capped {
            flags.push(ScoreFlag::RumorCapped);
        }
        if score.under_reported_boosted {
            flags.push(ScoreFlag::UnderReportedBoosted);
        }
        if score.emergency_eligible {
            flags.push(ScoreFlag::EmergencyEligible);
        }
        if breaking_hold {
            flags.push(ScoreFlag::BreakingHold);
        }
        Self {
            cluster_id,
            score,
            flags,
        }
    }
}

/// Stage 03 two-pass Claim Matrix status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClaimTrackerStatus {
    Corroborated,
    Developing,
    Disputed,
    Unverified,
    OfficialRecordOnly,
}

/// Neutral outlet framing perspective (zero Left/Right ideological labels).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FramingPerspective {
    pub outlet_name: String,
    pub parent_group: String,
    pub focus_summary: String,
    pub source_url: String,
}

/// Source citation carried by a synthesized story card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardSourceRef {
    pub source_id: String,
    pub source_name: String,
    pub parent_group: String,
    pub outlet_type: OutletType,
    pub url: String,
}

/// Stage 03 synthesized story card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoryCard {
    pub story_id: u64,
    pub cluster_id: u64,
    pub headline_neutral: String,
    pub summary_60w: String,
    pub word_count: u16,
    pub badge: VerificationTier,
    pub evidence_gap: Option<String>,
    pub d_frame: f32,
    pub framing_perspectives: Vec<FramingPerspective>,
    pub claim_tracker_status: ClaimTrackerStatus,
    pub primary_region: String,
    pub geo_mask: u64,
    pub topic_id: u8,
    pub controversy_id: u16,
    pub score: ObjectiveScore,
    pub sources: Vec<CardSourceRef>,
    pub published_at: i64,
    pub updated_at: i64,
}

impl StoryCard {
    /// Returns `true` when framing divergence crosses the display threshold and perspectives exist.
    #[inline]
    pub fn should_show_framing(&self) -> bool {
        self.d_frame >= FRAMING_DIVERGENCE_THRESHOLD && !self.framing_perspectives.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::VerificationTier;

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

    fn sample_article() -> RawArticle {
        RawArticle {
            article_id: RawArticle::compute_id("the_hindu_national", "https://example.com/a"),
            source_id: "the_hindu_national".to_string(),
            url: "https://example.com/a".to_string(),
            lang: "en".to_string(),
            published_at: 1_700_000_000,
            title: "Neutral headline".to_string(),
            body_text: "Grounded body text with 1,200 units.".to_string(),
            citations: vec!["https://example.com/primary".to_string()],
        }
    }

    fn sample_cluster() -> EventCluster {
        EventCluster {
            cluster_id: 42,
            articles: vec![sample_article()],
            wire_collapsed_count: 3,
            parent_groups: vec!["grp_hindu".to_string()],
            outlet_types: vec![OutletType::RegionalLocal],
            geo_scope: GeoScope {
                primary_region: "IN-KA-BLR".to_string(),
                region_ids: vec!["IN-KA-BLR".to_string(), "IN".to_string()],
                geo_mask: 0b1011,
            },
            entities: vec!["Karnataka".to_string()],
            centroid_vec: vec![0.1, -0.2, 0.3],
            last_material_update_at: 1_700_000_600,
        }
    }

    fn sample_card(d_frame: f32) -> StoryCard {
        StoryCard {
            story_id: 99,
            cluster_id: 42,
            headline_neutral: "Neutral headline".to_string(),
            summary_60w: "A neutral fifty-five word summary grounded in verified sources."
                .to_string(),
            word_count: 55,
            badge: VerificationTier::Verified,
            evidence_gap: None,
            d_frame,
            framing_perspectives: vec![FramingPerspective {
                outlet_name: "The Hindu".to_string(),
                parent_group: "grp_hindu".to_string(),
                focus_summary: "Focuses on regional implementation.".to_string(),
                source_url: "https://example.com/a".to_string(),
            }],
            claim_tracker_status: ClaimTrackerStatus::Corroborated,
            primary_region: "IN-KA-BLR".to_string(),
            geo_mask: 0b1011,
            topic_id: 4,
            controversy_id: 12,
            score: sample_objective(),
            sources: vec![CardSourceRef {
                source_id: "the_hindu_blr".to_string(),
                source_name: "The Hindu (Bengaluru)".to_string(),
                parent_group: "grp_hindu".to_string(),
                outlet_type: OutletType::RegionalLocal,
                url: "https://example.com/a".to_string(),
            }],
            published_at: 1_700_000_000,
            updated_at: 1_700_000_900,
        }
    }

    #[test]
    fn raw_article_compute_id_is_deterministic_and_input_sensitive() {
        let id = RawArticle::compute_id("the_hindu_national", "https://example.com/a");
        assert_eq!(
            id,
            RawArticle::compute_id("the_hindu_national", "https://example.com/a")
        );
        assert_ne!(
            id,
            RawArticle::compute_id("the_hindu_blr", "https://example.com/a")
        );
        assert_ne!(
            id,
            RawArticle::compute_id("the_hindu_national", "https://example.com/b")
        );
        // Separator avoids concatenation ambiguity across the pair boundary.
        assert_ne!(
            RawArticle::compute_id("ab", "c"),
            RawArticle::compute_id("a", "bc")
        );
    }

    #[test]
    fn contracts_round_trip_through_serde_json() {
        let article = sample_article();
        let article_json = serde_json::to_string(&article).expect("serialize article");
        let article_back: RawArticle =
            serde_json::from_str(&article_json).expect("deserialize article");
        assert_eq!(article_back, article);

        let cluster = sample_cluster();
        let cluster_json = serde_json::to_string(&cluster).expect("serialize cluster");
        let cluster_back: EventCluster =
            serde_json::from_str(&cluster_json).expect("deserialize cluster");
        assert_eq!(cluster_back, cluster);

        let card = sample_card(0.31);
        let card_json = serde_json::to_string(&card).expect("serialize card");
        let card_back: StoryCard = serde_json::from_str(&card_json).expect("deserialize card");
        assert_eq!(card_back, card);
    }

    #[test]
    fn scored_cluster_derives_flags_in_stable_order() {
        let mut score = sample_objective();
        let plain = ScoredCluster::from_objective(7, score, false);
        assert_eq!(plain.cluster_id, 7);
        assert!(plain.flags.is_empty());

        score.rumor_capped = true;
        score.under_reported_boosted = true;
        score.emergency_eligible = true;
        let full = ScoredCluster::from_objective(8, score, true);
        assert_eq!(
            full.flags,
            vec![
                ScoreFlag::RumorCapped,
                ScoreFlag::UnderReportedBoosted,
                ScoreFlag::EmergencyEligible,
                ScoreFlag::BreakingHold,
            ]
        );

        let held_only = ScoredCluster::from_objective(9, sample_objective(), true);
        assert_eq!(held_only.flags, vec![ScoreFlag::BreakingHold]);

        let json = serde_json::to_string(&full).expect("serialize scored cluster");
        let back: ScoredCluster = serde_json::from_str(&json).expect("deserialize scored cluster");
        assert_eq!(back, full);
    }

    #[test]
    fn framing_visibility_tracks_divergence_threshold() {
        assert_eq!(FRAMING_DIVERGENCE_THRESHOLD, 0.28);
        assert!(!sample_card(0.0).should_show_framing());
        assert!(!sample_card(0.279).should_show_framing());
        assert!(sample_card(0.28).should_show_framing());
        assert!(sample_card(0.75).should_show_framing());

        let mut empty_perspectives = sample_card(0.75);
        empty_perspectives.framing_perspectives.clear();
        assert!(!empty_perspectives.should_show_framing());
    }

    #[test]
    fn claim_tracker_status_and_verification_tier_serialize_cleanly() {
        for status in [
            ClaimTrackerStatus::Corroborated,
            ClaimTrackerStatus::Developing,
            ClaimTrackerStatus::Disputed,
            ClaimTrackerStatus::Unverified,
            ClaimTrackerStatus::OfficialRecordOnly,
        ] {
            let json = serde_json::to_string(&status).expect("serialize status");
            let back: ClaimTrackerStatus =
                serde_json::from_str(&json).expect("deserialize status");
            assert_eq!(back, status);
        }

        for tier in [
            VerificationTier::Verified,
            VerificationTier::Developing,
            VerificationTier::UnverifiedClaim,
        ] {
            let json = serde_json::to_string(&tier).expect("serialize tier");
            let back: VerificationTier = serde_json::from_str(&json).expect("deserialize tier");
            assert_eq!(back, tier);
        }
    }
}
