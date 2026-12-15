//! Stage 01/02 multi-day Storyline Timeline Linking & Material-Update Detector.
//!
//! Single breaking events live inside `EventCluster` (`Δt ≤ 36h`). Related events spread over
//! days or weeks (for example, an RBI rate-cut circular, subsequent bank EMI revisions, and an
//! inflation print) are linked into one evolving [`Storyline`] timeline.
//!
//! Stage 02 freshness decay uses [`Storyline::last_material_update_at`], which advances only when
//! a linked cluster introduces a verified *material factual update* (new grounded facts, a new
//! independent parent group, an official primary record, or a verification upgrade), never on
//! repetitive rehashes or re-syndications.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::contracts::{EventCluster, GeoScope};
use crate::lint::extract_numeric_tokens;
use crate::scoring::{OutletType, VerificationTier};

/// Why a linked cluster counts as a material factual update to an existing storyline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MaterialUpdateKind {
    /// First event that opened the storyline.
    InitialEvent,
    /// A new `OutletType::OfficialPrimary` source joined the storyline.
    OfficialPrimaryRecord,
    /// A new independent parent media group corroborated the storyline.
    NewCorroboratingGroup,
    /// New grounded numeric tokens or new named entities were introduced.
    NewGroundedFacts,
    /// The storyline verification tier improved (`UnverifiedClaim → Developing → Verified`).
    VerificationUpgrade,
}

/// Deterministic material-update evaluation for a linked cluster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialUpdateAssessment {
    pub is_material: bool,
    pub reasons: Vec<MaterialUpdateKind>,
    pub new_numeric_tokens: Vec<String>,
    pub new_entities: Vec<String>,
    pub new_parent_groups: Vec<String>,
}

/// One linked cluster milestone on a storyline's chronological timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineNode {
    pub cluster_id: u64,
    pub headline: String,
    pub timestamp: i64,
    pub primary_region: String,
    pub verification_tier: VerificationTier,
    pub parent_group_count: u16,
    pub material_update: bool,
    pub reasons: Vec<MaterialUpdateKind>,
}

/// Evolving multi-day storyline aggregating related event clusters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Storyline {
    pub storyline_id: u64,
    pub title: String,
    pub primary_region: String,
    pub geo_mask: u64,
    pub entities: Vec<String>,
    pub centroid_vec: Vec<f32>,
    pub parent_groups: Vec<String>,
    pub numeric_facts: Vec<String>,
    pub best_verification_tier: VerificationTier,
    pub timeline: Vec<TimelineNode>,
    pub created_at: i64,
    pub last_seen_at: i64,
    pub last_material_update_at: i64,
}

/// Link thresholds for [`StorylineTracker`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StorylineConfig {
    pub max_link_gap_secs: i64,
    pub cosine_threshold: f32,
    pub min_entity_overlap: usize,
    pub require_geo_overlap_when_present: bool,
}

impl Default for StorylineConfig {
    fn default() -> Self {
        Self {
            max_link_gap_secs: 14 * 24 * 3600,
            cosine_threshold: 0.74,
            min_entity_overlap: 1,
            require_geo_overlap_when_present: false,
        }
    }
}

/// Cluster metadata fed into [`StorylineTracker::link_cluster`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StorylineInput {
    pub cluster_id: u64,
    pub headline: String,
    pub timestamp: i64,
    pub centroid_vec: Vec<f32>,
    pub entities: Vec<String>,
    pub geo_scope: GeoScope,
    pub parent_groups: Vec<String>,
    pub outlet_types: Vec<OutletType>,
    pub verification_tier: VerificationTier,
    pub fact_texts: Vec<String>,
}

impl StorylineInput {
    /// Builds a storyline input from a Stage 01 [`EventCluster`].
    pub fn from_cluster(
        cluster: &EventCluster,
        headline: String,
        verification_tier: VerificationTier,
    ) -> Self {
        let mut fact_texts = Vec::with_capacity(cluster.articles.len() * 2);
        for article in &cluster.articles {
            if !article.title.is_empty() {
                fact_texts.push(article.title.clone());
            }
            if !article.body_text.is_empty() {
                fact_texts.push(article.body_text.clone());
            }
        }
        Self {
            cluster_id: cluster.cluster_id,
            headline,
            timestamp: cluster.last_material_update_at,
            centroid_vec: cluster.centroid_vec.clone(),
            entities: cluster.entities.clone(),
            geo_scope: cluster.geo_scope.clone(),
            parent_groups: cluster.parent_groups.clone(),
            outlet_types: cluster.outlet_types.clone(),
            verification_tier,
            fact_texts,
        }
    }
}

/// Outcome of linking one cluster into the storyline tracker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StorylineLinkDecision {
    NewStoryline {
        storyline_id: u64,
    },
    LinkedToStoryline {
        storyline_id: u64,
        cosine: f32,
        entity_overlap: usize,
        assessment: MaterialUpdateAssessment,
    },
}

/// Deterministic multi-day storyline tracker with bounded memory eviction.
#[derive(Debug, Clone)]
pub struct StorylineTracker {
    config: StorylineConfig,
    storylines: BTreeMap<u64, Storyline>,
    official_primary_seen: BTreeSet<u64>,
    next_storyline_id: u64,
}

impl Default for StorylineTracker {
    fn default() -> Self {
        Self::new(StorylineConfig::default())
    }
}

impl StorylineTracker {
    pub fn new(config: StorylineConfig) -> Self {
        Self {
            config,
            storylines: BTreeMap::new(),
            official_primary_seen: BTreeSet::new(),
            next_storyline_id: 1,
        }
    }

    /// Links a cluster to the highest-cosine eligible active storyline, or creates a new one.
    pub fn link_cluster(&mut self, input: StorylineInput) -> StorylineLinkDecision {
        let fact_tokens = extract_fact_tokens(&input.fact_texts);
        let input_entities = sorted_unique(input.entities.iter().cloned());
        let input_groups = sorted_unique(input.parent_groups.iter().cloned());
        let input_has_official = input.outlet_types.contains(&OutletType::OfficialPrimary);
        let input_vec = normalize_vec(&input.centroid_vec);

        let max_gap = self.config.max_link_gap_secs.max(0) as u64;
        let mut best: Option<(u64, f32, usize)> = None;
        for (&id, storyline) in &self.storylines {
            if input.timestamp.abs_diff(storyline.last_seen_at) > max_gap {
                continue;
            }
            if self.config.require_geo_overlap_when_present
                && storyline.geo_mask != 0
                && input.geo_scope.geo_mask != 0
                && (storyline.geo_mask & input.geo_scope.geo_mask) == 0
            {
                continue;
            }
            let entity_overlap = count_entity_overlap(&storyline.entities, &input_entities);
            if entity_overlap < self.config.min_entity_overlap {
                continue;
            }
            let cosine = cosine_similarity(&storyline.centroid_vec, &input_vec);
            if cosine < self.config.cosine_threshold {
                continue;
            }
            match best {
                None => best = Some((id, cosine, entity_overlap)),
                Some((best_id, best_cos, _))
                    if cosine > best_cos || (cosine == best_cos && id < best_id) =>
                {
                    best = Some((id, cosine, entity_overlap));
                }
                _ => {}
            }
        }

        if let Some((storyline_id, cosine, entity_overlap)) = best {
            let previously_official = self.official_primary_seen.contains(&storyline_id);
            let assessment = {
                let storyline = self
                    .storylines
                    .get_mut(&storyline_id)
                    .expect("selected storyline must exist");

                let new_numeric_tokens: Vec<String> = fact_tokens
                    .iter()
                    .filter(|token| storyline.numeric_facts.binary_search(token).is_err())
                    .cloned()
                    .collect();

                let new_entities: Vec<String> = input_entities
                    .iter()
                    .filter(|entity| storyline.entities.binary_search(entity).is_err())
                    .cloned()
                    .collect();

                let new_parent_groups: Vec<String> = input_groups
                    .iter()
                    .filter(|group| storyline.parent_groups.binary_search(group).is_err())
                    .cloned()
                    .collect();

                let official_record = input_has_official && !previously_official;
                let verification_upgrade = tier_rank(input.verification_tier)
                    > tier_rank(storyline.best_verification_tier);

                let mut reasons = Vec::with_capacity(4);
                if official_record {
                    reasons.push(MaterialUpdateKind::OfficialPrimaryRecord);
                }
                if !new_parent_groups.is_empty() {
                    reasons.push(MaterialUpdateKind::NewCorroboratingGroup);
                }
                if !new_numeric_tokens.is_empty() || !new_entities.is_empty() {
                    reasons.push(MaterialUpdateKind::NewGroundedFacts);
                }
                if verification_upgrade {
                    reasons.push(MaterialUpdateKind::VerificationUpgrade);
                }

                let assessment = MaterialUpdateAssessment {
                    is_material: !reasons.is_empty(),
                    reasons: reasons.clone(),
                    new_numeric_tokens,
                    new_entities,
                    new_parent_groups,
                };

                let node = TimelineNode {
                    cluster_id: input.cluster_id,
                    headline: input.headline.clone(),
                    timestamp: input.timestamp,
                    primary_region: input.geo_scope.primary_region.clone(),
                    verification_tier: input.verification_tier,
                    parent_group_count: input_groups.len().min(u16::MAX as usize) as u16,
                    material_update: assessment.is_material,
                    reasons,
                };

                storyline.last_seen_at = storyline.last_seen_at.max(input.timestamp);
                if assessment.is_material {
                    storyline.last_material_update_at =
                        storyline.last_material_update_at.max(input.timestamp);
                }

                merge_sorted_unique(&mut storyline.entities, &input_entities);
                merge_sorted_unique(&mut storyline.parent_groups, &input_groups);
                let new_fact_vec: Vec<String> = fact_tokens.iter().cloned().collect();
                merge_sorted_unique(&mut storyline.numeric_facts, &new_fact_vec);

                storyline.geo_mask |= input.geo_scope.geo_mask;
                if storyline.primary_region.is_empty() && !input.geo_scope.primary_region.is_empty()
                {
                    storyline.primary_region = input.geo_scope.primary_region.clone();
                }
                if verification_upgrade {
                    storyline.best_verification_tier = input.verification_tier;
                }
                storyline.centroid_vec = update_centroid(
                    &storyline.centroid_vec,
                    &input_vec,
                    storyline.timeline.len(),
                );
                let insert_at = storyline
                    .timeline
                    .partition_point(|node| node.timestamp <= input.timestamp);
                storyline.timeline.insert(insert_at, node);

                assessment
            };

            if input_has_official {
                self.official_primary_seen.insert(storyline_id);
            }

            return StorylineLinkDecision::LinkedToStoryline {
                storyline_id,
                cosine,
                entity_overlap,
                assessment,
            };
        }

        let storyline_id = self.next_storyline_id;
        self.next_storyline_id = self.next_storyline_id.wrapping_add(1);
        let node = TimelineNode {
            cluster_id: input.cluster_id,
            headline: input.headline.clone(),
            timestamp: input.timestamp,
            primary_region: input.geo_scope.primary_region.clone(),
            verification_tier: input.verification_tier,
            parent_group_count: input_groups.len().min(u16::MAX as usize) as u16,
            material_update: true,
            reasons: vec![MaterialUpdateKind::InitialEvent],
        };
        let storyline = Storyline {
            storyline_id,
            title: input.headline,
            primary_region: input.geo_scope.primary_region,
            geo_mask: input.geo_scope.geo_mask,
            entities: input_entities,
            centroid_vec: input_vec,
            parent_groups: input_groups,
            numeric_facts: fact_tokens.into_iter().collect(),
            best_verification_tier: input.verification_tier,
            timeline: vec![node],
            created_at: input.timestamp,
            last_seen_at: input.timestamp,
            last_material_update_at: input.timestamp,
        };
        self.storylines.insert(storyline_id, storyline);
        if input_has_official {
            self.official_primary_seen.insert(storyline_id);
        }
        StorylineLinkDecision::NewStoryline { storyline_id }
    }

    /// Returns hours since the last verified material update, clamped `>= 0.0`, ready for
    /// [`crate::scoring::ClusterScoreInput::hours_since_material_update`].
    pub fn hours_since_material_update(&self, storyline_id: u64, now_unix: i64) -> Option<f32> {
        let storyline = self.storylines.get(&storyline_id)?;
        let delta_secs = now_unix.saturating_sub(storyline.last_material_update_at);
        let clamped = delta_secs.max(0);
        Some(clamped as f32 / 3600.0)
    }

    /// Removes storylines whose `last_seen_at` is strictly before `min_last_seen_at`.
    pub fn evict_inactive_before(&mut self, min_last_seen_at: i64) -> usize {
        let state_before = self.storylines.len();
        self.storylines
            .retain(|_, storyline| storyline.last_seen_at >= min_last_seen_at);
        let removed = state_before - self.storylines.len();
        if removed > 0 {
            self.official_primary_seen
                .retain(|id| self.storylines.contains_key(id));
        }
        removed
    }

    #[inline]
    pub fn get(&self, storyline_id: u64) -> Option<&Storyline> {
        self.storylines.get(&storyline_id)
    }

    /// Returns all storylines sorted deterministically by ascending `storyline_id`.
    pub fn storylines(&self) -> Vec<&Storyline> {
        self.storylines.values().collect()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.storylines.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.storylines.is_empty()
    }
}

/// Higher rank means stronger verification.
#[inline]
fn tier_rank(tier: VerificationTier) -> u8 {
    match tier {
        VerificationTier::UnverifiedClaim => 0,
        VerificationTier::Developing => 1,
        VerificationTier::Verified => 2,
    }
}

fn sorted_unique<I>(items: I) -> Vec<String>
where
    I: IntoIterator<Item = String>,
{
    let mut set = BTreeSet::new();
    for item in items {
        set.insert(item);
    }
    set.into_iter().collect()
}

fn merge_sorted_unique(target: &mut Vec<String>, incoming: &[String]) {
    if incoming.is_empty() {
        return;
    }
    let mut set: BTreeSet<String> = target.drain(..).collect();
    for item in incoming {
        set.insert(item.clone());
    }
    target.extend(set);
}

fn extract_fact_tokens(fact_texts: &[String]) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    for text in fact_texts {
        for token in extract_numeric_tokens(text) {
            tokens.insert(token);
        }
    }
    tokens
}

/// Zero-alloc O(|a| + |b|) intersection count over two sorted, deduplicated entity slices.
fn count_entity_overlap(story_entities: &[String], input_entities: &[String]) -> usize {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut count = 0usize;
    while i < story_entities.len() && j < input_entities.len() {
        match story_entities[i].cmp(&input_entities[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

fn normalize_vec(v: &[f32]) -> Vec<f32> {
    let mut norm_sq = 0.0f32;
    for &x in v {
        norm_sq += x * x;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return vec![0.0; v.len()];
    }
    let inv = 1.0 / norm;
    v.iter().map(|&x| x * inv).collect()
}

fn update_centroid(current: &[f32], incoming: &[f32], prior_count: usize) -> Vec<f32> {
    if incoming.is_empty() {
        return current.to_vec();
    }
    if current.is_empty() || current.len() != incoming.len() {
        return normalize_vec(incoming);
    }
    let weight = prior_count.max(1) as f32;
    let mut merged = Vec::with_capacity(current.len());
    for (&cur, &new) in current.iter().zip(incoming.iter()) {
        merged.push(cur * weight + new);
    }
    normalize_vec(&merged)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if !dot.is_finite() || !norm_a.is_finite() || !norm_b.is_finite() {
        return 0.0;
    }
    if norm_a <= 0.0 || norm_b <= 0.0 {
        return 0.0;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return 0.0;
    }
    (dot / denom).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::RawArticle;
    use crate::scoring::{ActionClass, ClusterScoreInput, ScoringParams, score_cluster};

    const T0: i64 = 1_700_000_000;
    const HOUR: i64 = 3600;
    const DAY: i64 = 24 * HOUR;

    fn geo_scope(region: &str, mask: u64) -> GeoScope {
        GeoScope {
            primary_region: region.to_string(),
            region_ids: vec![region.to_string()],
            geo_mask: mask,
        }
    }

    fn rbi_day1_input() -> StorylineInput {
        StorylineInput {
            cluster_id: 10,
            headline: "RBI cuts repo rate by 25 bps to 6.00%".to_string(),
            timestamp: T0,
            centroid_vec: vec![1.0, 0.0, 0.0],
            entities: vec!["RBI".to_string(), "Repo Rate".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_rbi_press".to_string()],
            outlet_types: vec![OutletType::RegionalLocal],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec![
                "Reserve Bank of India cut the repo rate by 25 bps to 6.00 percent.".to_string(),
            ],
        }
    }

    fn assert_new(decision: StorylineLinkDecision, expected_id: u64) {
        match decision {
            StorylineLinkDecision::NewStoryline { storyline_id } => {
                assert_eq!(storyline_id, expected_id);
            }
            other => panic!("expected new storyline {expected_id}, got {other:?}"),
        }
    }

    fn linked_parts(
        decision: StorylineLinkDecision,
    ) -> (u64, f32, usize, MaterialUpdateAssessment) {
        match decision {
            StorylineLinkDecision::LinkedToStoryline {
                storyline_id,
                cosine,
                entity_overlap,
                assessment,
            } => (storyline_id, cosine, entity_overlap, assessment),
            other => panic!("expected linked storyline, got {other:?}"),
        }
    }

    #[test]
    fn multi_day_rbi_storyline_links_and_tracks_material_updates() {
        let mut tracker = StorylineTracker::new(StorylineConfig::default());
        assert!(tracker.is_empty());
        assert_eq!(tracker.len(), 0);

        assert_new(tracker.link_cluster(rbi_day1_input()), 1);
        assert_eq!(tracker.len(), 1);
        let created = tracker.get(1).expect("storyline 1 exists");
        assert_eq!(created.timeline.len(), 1);
        assert!(created.timeline[0].material_update);
        assert_eq!(
            created.timeline[0].reasons,
            vec![MaterialUpdateKind::InitialEvent]
        );
        assert_eq!(created.last_material_update_at, T0);
        assert_eq!(created.last_seen_at, T0);
        assert_eq!(created.created_at, T0);
        assert_eq!(created.best_verification_tier, VerificationTier::Developing);
        assert!(created.numeric_facts.contains(&"25".to_string()));
        assert!(created.numeric_facts.contains(&"6.00".to_string()));

        let day3_ts = T0 + 2 * DAY;
        let day3 = StorylineInput {
            cluster_id: 11,
            headline: "Commercial banks cut home loan EMIs after RBI rate cut".to_string(),
            timestamp: day3_ts,
            centroid_vec: vec![0.95, 0.2, 0.0],
            entities: vec!["RBI".to_string(), "Home Loan EMI".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_bank_b".to_string()],
            outlet_types: vec![OutletType::Business],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec![
                "Major banks revised home loan EMIs to 5.75 percent, passing on the 25 bps cut."
                    .to_string(),
            ],
        };
        let (linked_id, cosine, entity_overlap, assessment) =
            linked_parts(tracker.link_cluster(day3));

        assert_eq!(linked_id, 1);
        assert!(cosine >= 0.74);
        assert_eq!(entity_overlap, 1);
        assert!(assessment.is_material);
        assert!(
            assessment
                .reasons
                .contains(&MaterialUpdateKind::NewGroundedFacts)
        );
        assert!(
            assessment
                .reasons
                .contains(&MaterialUpdateKind::NewCorroboratingGroup)
        );
        assert_eq!(assessment.new_numeric_tokens, vec!["5.75".to_string()]);
        assert_eq!(assessment.new_entities, vec!["Home Loan EMI".to_string()]);
        assert_eq!(assessment.new_parent_groups, vec!["grp_bank_b".to_string()]);

        assert_eq!(tracker.len(), 1);
        let storyline = tracker.get(1).expect("storyline 1 exists");
        assert_eq!(storyline.timeline.len(), 2);
        assert_eq!(storyline.timeline[0].timestamp, T0);
        assert_eq!(storyline.timeline[1].timestamp, day3_ts);
        assert_eq!(storyline.timeline[1].cluster_id, 11);
        assert!(storyline.timeline[1].material_update);
        assert_eq!(storyline.last_material_update_at, day3_ts);
        assert_eq!(storyline.last_seen_at, day3_ts);
        assert_eq!(
            storyline.entities,
            vec!["Home Loan EMI", "RBI", "Repo Rate"]
        );
        assert_eq!(storyline.parent_groups, vec!["grp_bank_b", "grp_rbi_press"]);
        assert!(storyline.numeric_facts.contains(&"5.75".to_string()));
        assert!(storyline.numeric_facts.contains(&"25".to_string()));
        assert!(storyline.numeric_facts.contains(&"6.00".to_string()));

        let listed = tracker.storylines();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].storyline_id, 1);
    }

    #[test]
    fn rehash_without_new_facts_does_not_advance_material_update() {
        let mut tracker = StorylineTracker::new(StorylineConfig::default());
        assert_new(tracker.link_cluster(rbi_day1_input()), 1);

        let day2_ts = T0 + DAY;
        let rehash = StorylineInput {
            cluster_id: 12,
            headline: "Explained: what the RBI repo rate cut means for your EMI".to_string(),
            timestamp: day2_ts,
            centroid_vec: vec![0.99, 0.01, 0.0],
            entities: vec!["RBI".to_string(), "Repo Rate".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_rbi_press".to_string()],
            outlet_types: vec![OutletType::RegionalLocal],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec![
                "RBI kept the repo rate at 6.00 percent after the 25 bps cut.".to_string(),
            ],
        };
        let (linked_id, _, _, assessment) = linked_parts(tracker.link_cluster(rehash));
        assert_eq!(linked_id, 1);
        assert!(!assessment.is_material);
        assert!(assessment.reasons.is_empty());
        assert!(assessment.new_numeric_tokens.is_empty());
        assert!(assessment.new_entities.is_empty());
        assert!(assessment.new_parent_groups.is_empty());

        let storyline = tracker.get(1).expect("storyline 1 exists");
        assert_eq!(storyline.timeline.len(), 2);
        assert!(!storyline.timeline[1].material_update);
        assert!(storyline.timeline[1].reasons.is_empty());
        assert_eq!(storyline.last_seen_at, day2_ts);
        assert_eq!(storyline.last_material_update_at, T0);

        assert_eq!(tracker.hours_since_material_update(1, day2_ts), Some(24.0));
        assert_eq!(
            tracker.hours_since_material_update(1, T0 + 2 * DAY),
            Some(48.0)
        );
    }

    #[test]
    fn verification_upgrade_and_official_primary_trigger_material_updates() {
        let mut tracker = StorylineTracker::new(StorylineConfig::default());
        let initial = StorylineInput {
            cluster_id: 20,
            headline: "Unconfirmed report on bank liquidity window".to_string(),
            timestamp: T0,
            centroid_vec: vec![0.8, 0.6, 0.0],
            entities: vec!["RBI".to_string(), "Liquidity Window".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_a".to_string()],
            outlet_types: vec![OutletType::Independent],
            verification_tier: VerificationTier::UnverifiedClaim,
            fact_texts: vec!["Report mentions a 10 billion rupee liquidity window.".to_string()],
        };
        assert_new(tracker.link_cluster(initial), 1);

        let upgrade = StorylineInput {
            cluster_id: 21,
            headline: "RBI confirms bank liquidity window".to_string(),
            timestamp: T0 + HOUR,
            centroid_vec: vec![0.8, 0.6, 0.0],
            entities: vec!["RBI".to_string(), "Liquidity Window".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_a".to_string()],
            outlet_types: vec![OutletType::Independent],
            verification_tier: VerificationTier::Verified,
            fact_texts: vec!["Report mentions a 10 billion rupee liquidity window.".to_string()],
        };
        let (_, _, _, upgrade_assessment) = linked_parts(tracker.link_cluster(upgrade));
        assert!(upgrade_assessment.is_material);
        assert_eq!(
            upgrade_assessment.reasons,
            vec![MaterialUpdateKind::VerificationUpgrade]
        );
        let storyline = tracker.get(1).expect("storyline 1 exists");
        assert_eq!(storyline.best_verification_tier, VerificationTier::Verified);
        assert_eq!(storyline.last_material_update_at, T0 + HOUR);

        let official = StorylineInput {
            cluster_id: 22,
            headline: "RBI circular: liquidity window operational".to_string(),
            timestamp: T0 + 2 * HOUR,
            centroid_vec: vec![0.8, 0.6, 0.0],
            entities: vec!["RBI".to_string(), "Liquidity Window".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_a".to_string()],
            outlet_types: vec![OutletType::OfficialPrimary],
            verification_tier: VerificationTier::Verified,
            fact_texts: vec!["Report mentions a 10 billion rupee liquidity window.".to_string()],
        };
        let (_, _, _, official_assessment) = linked_parts(tracker.link_cluster(official));
        assert!(official_assessment.is_material);
        assert_eq!(
            official_assessment.reasons,
            vec![MaterialUpdateKind::OfficialPrimaryRecord]
        );
        let storyline = tracker.get(1).expect("storyline 1 exists");
        assert_eq!(storyline.last_material_update_at, T0 + 2 * HOUR);

        let repeat_official = StorylineInput {
            cluster_id: 23,
            headline: "RBI circular re-syndicated".to_string(),
            timestamp: T0 + 3 * HOUR,
            centroid_vec: vec![0.8, 0.6, 0.0],
            entities: vec!["RBI".to_string(), "Liquidity Window".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_a".to_string()],
            outlet_types: vec![OutletType::OfficialPrimary],
            verification_tier: VerificationTier::Verified,
            fact_texts: vec!["Report mentions a 10 billion rupee liquidity window.".to_string()],
        };
        let (_, _, _, repeat_assessment) = linked_parts(tracker.link_cluster(repeat_official));
        assert!(!repeat_assessment.is_material);
        let storyline = tracker.get(1).expect("storyline 1 exists");
        assert_eq!(storyline.last_seen_at, T0 + 3 * HOUR);
        assert_eq!(storyline.last_material_update_at, T0 + 2 * HOUR);
        assert_eq!(storyline.timeline.len(), 4);
    }

    #[test]
    fn rejects_links_when_gap_cosine_entity_or_geo_fails() {
        let mut tracker = StorylineTracker::new(StorylineConfig::default());
        assert_new(tracker.link_cluster(rbi_day1_input()), 1);

        // Gap exceeds max_link_gap_secs (14 days + 1 second).
        let too_old = StorylineInput {
            cluster_id: 31,
            headline: "RBI policy review".to_string(),
            timestamp: T0 + 14 * DAY + 1,
            centroid_vec: vec![1.0, 0.0, 0.0],
            entities: vec!["RBI".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_new".to_string()],
            outlet_types: vec![OutletType::Business],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec!["RBI review mentions 25 bps.".to_string()],
        };
        assert_new(tracker.link_cluster(too_old), 2);

        // Cosine below threshold.
        let orthogonal = StorylineInput {
            cluster_id: 32,
            headline: "RBI orthogonal topic".to_string(),
            timestamp: T0 + DAY,
            centroid_vec: vec![0.0, 1.0, 0.0],
            entities: vec!["RBI".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_new".to_string()],
            outlet_types: vec![OutletType::Business],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec!["Unrelated numbers 99.".to_string()],
        };
        assert_new(tracker.link_cluster(orthogonal), 3);

        // Entity overlap == 0.
        let no_entity_overlap = StorylineInput {
            cluster_id: 33,
            headline: "SEBI board meeting".to_string(),
            timestamp: T0 + DAY,
            centroid_vec: vec![1.0, 0.0, 0.0],
            entities: vec!["SEBI".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_rbi_press".to_string()],
            outlet_types: vec![OutletType::Business],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec!["SEBI meeting notes 10 items.".to_string()],
        };
        assert_new(tracker.link_cluster(no_entity_overlap), 4);

        assert_eq!(tracker.len(), 4);
        let ids: Vec<u64> = tracker
            .storylines()
            .iter()
            .map(|s| s.storyline_id)
            .collect();
        assert_eq!(ids, vec![1, 2, 3, 4]);

        // Geo overlap is enforced only when enabled and both masks are present.
        let mut geo_tracker = StorylineTracker::new(StorylineConfig {
            require_geo_overlap_when_present: true,
            ..StorylineConfig::default()
        });
        assert_new(geo_tracker.link_cluster(rbi_day1_input()), 1);

        let disjoint_geo = StorylineInput {
            cluster_id: 34,
            headline: "RBI update abroad".to_string(),
            timestamp: T0 + HOUR,
            centroid_vec: vec![1.0, 0.0, 0.0],
            entities: vec!["RBI".to_string()],
            geo_scope: geo_scope("SEA-SG", 0b10),
            parent_groups: vec!["grp_rbi_press".to_string()],
            outlet_types: vec![OutletType::RegionalLocal],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec!["Repo rate remains 6.00 percent and 25 bps.".to_string()],
        };
        assert_new(geo_tracker.link_cluster(disjoint_geo), 2);

        let missing_geo_mask = StorylineInput {
            cluster_id: 35,
            headline: "RBI update with no geo mask".to_string(),
            timestamp: T0 + HOUR,
            centroid_vec: vec![1.0, 0.0, 0.0],
            entities: vec!["RBI".to_string()],
            geo_scope: geo_scope("", 0),
            parent_groups: vec!["grp_rbi_press".to_string()],
            outlet_types: vec![OutletType::RegionalLocal],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec!["Repo rate remains 6.00 percent and 25 bps.".to_string()],
        };
        assert_eq!(
            linked_parts(geo_tracker.link_cluster(missing_geo_mask)).0,
            1
        );
    }

    #[test]
    fn cosine_tie_breaks_by_lowest_storyline_id() {
        let mut tracker = StorylineTracker::new(StorylineConfig::default());
        assert_new(tracker.link_cluster(rbi_day1_input()), 1);

        let second = StorylineInput {
            cluster_id: 41,
            headline: "SEBI circular".to_string(),
            timestamp: T0,
            centroid_vec: vec![1.0, 0.0, 0.0],
            entities: vec!["SEBI".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_sebi".to_string()],
            outlet_types: vec![OutletType::OfficialPrimary],
            verification_tier: VerificationTier::Verified,
            fact_texts: vec!["SEBI circular 42.".to_string()],
        };
        assert_new(tracker.link_cluster(second), 2);

        let bridging = StorylineInput {
            cluster_id: 42,
            headline: "RBI and SEBI joint note".to_string(),
            timestamp: T0 + HOUR,
            centroid_vec: vec![1.0, 0.0, 0.0],
            entities: vec!["RBI".to_string(), "SEBI".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_joint".to_string()],
            outlet_types: vec![OutletType::NationalDaily],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec!["Joint note repeats 25 bps and 6.00, adds 42.".to_string()],
        };
        let (linked_id, cosine, entity_overlap, _) = linked_parts(tracker.link_cluster(bridging));
        assert_eq!(linked_id, 1);
        assert!((cosine - 1.0).abs() < 1e-6);
        assert_eq!(entity_overlap, 1);
        assert_eq!(tracker.get(1).expect("storyline 1").timeline.len(), 2);
        assert_eq!(tracker.get(2).expect("storyline 2").timeline.len(), 1);
    }

    #[test]
    fn material_update_hours_feed_stage02_freshness_decay() {
        let mut tracker = StorylineTracker::new(StorylineConfig::default());
        assert_new(tracker.link_cluster(rbi_day1_input()), 1);

        let day2_rehash = StorylineInput {
            cluster_id: 50,
            headline: "RBI rehash".to_string(),
            timestamp: T0 + 2 * DAY,
            centroid_vec: vec![1.0, 0.0, 0.0],
            entities: vec!["RBI".to_string(), "Repo Rate".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_rbi_press".to_string()],
            outlet_types: vec![OutletType::RegionalLocal],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec![
                "Reserve Bank of India cut the repo rate by 25 bps to 6.00 percent.".to_string(),
            ],
        };
        let (_, _, _, assessment) = linked_parts(tracker.link_cluster(day2_rehash));
        assert!(!assessment.is_material);

        let now = T0 + 3 * DAY;
        let storyline = tracker.get(1).expect("storyline 1");
        assert_eq!(storyline.last_seen_at, T0 + 2 * DAY);
        assert_eq!(storyline.last_material_update_at, T0);

        let hours_material = tracker
            .hours_since_material_update(1, now)
            .expect("storyline 1 hours");
        assert_eq!(hours_material, 72.0);
        assert_eq!(tracker.hours_since_material_update(1, T0 - HOUR), Some(0.0));
        assert_eq!(tracker.hours_since_material_update(999, now), None);

        let params = ScoringParams::default();
        let base = ClusterScoreInput {
            domain_score: 8.0,
            population_scale: 8.0,
            action_class: ActionClass::Enacted,
            evidence_score: 8.0,
            parent_group_types: vec![OutletType::OfficialPrimary, OutletType::RegionalLocal],
            camp_correlation_rho: 0.1,
            region_vetted_count: 12,
            hours_since_material_update: hours_material,
            gravity_half_life_hours: 24.0,
            gravity_exponent: 1.2,
        };
        let from_material = score_cluster(&base, &params);

        let mut from_last_seen = base.clone();
        from_last_seen.hours_since_material_update = (now - storyline.last_seen_at) as f32 / 3600.0;
        let from_seen = score_cluster(&from_last_seen, &params);

        assert!(from_material.freshness < from_seen.freshness);
        let expected = (1.0 / (1.0 + 72.0f32 / 24.0).powf(1.2)).clamp(0.0, 1.0);
        assert!((from_material.freshness - expected).abs() < 1e-6);
    }

    #[test]
    fn evict_inactive_before_purges_stale_storylines() {
        let mut tracker = StorylineTracker::new(StorylineConfig::default());
        assert_new(tracker.link_cluster(rbi_day1_input()), 1);

        let sebi = StorylineInput {
            cluster_id: 60,
            headline: "SEBI board meeting".to_string(),
            timestamp: T0 + 5 * DAY,
            centroid_vec: vec![0.0, 1.0, 0.0],
            entities: vec!["SEBI".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_sebi".to_string()],
            outlet_types: vec![OutletType::Business],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec!["SEBI agenda 17 items.".to_string()],
        };
        assert_new(tracker.link_cluster(sebi), 2);

        let rbi_rehash = StorylineInput {
            cluster_id: 61,
            headline: "RBI rehash".to_string(),
            timestamp: T0 + 6 * DAY,
            centroid_vec: vec![1.0, 0.0, 0.0],
            entities: vec!["RBI".to_string(), "Repo Rate".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_rbi_press".to_string()],
            outlet_types: vec![OutletType::RegionalLocal],
            verification_tier: VerificationTier::Developing,
            fact_texts: vec![
                "Reserve Bank of India cut the repo rate by 25 bps to 6.00 percent.".to_string(),
            ],
        };
        assert_eq!(linked_parts(tracker.link_cluster(rbi_rehash)).0, 1);

        assert_eq!(tracker.len(), 2);
        assert_eq!(tracker.evict_inactive_before(T0 + 5 * DAY), 0);
        assert_eq!(tracker.len(), 2);

        assert_eq!(tracker.evict_inactive_before(T0 + 6 * DAY), 1);
        assert_eq!(tracker.len(), 1);
        assert!(tracker.get(2).is_none());
        assert!(tracker.get(1).is_some());

        assert_eq!(tracker.evict_inactive_before(T0 + 100 * DAY), 1);
        assert!(tracker.is_empty());
        assert!(tracker.storylines().is_empty());
    }

    #[test]
    fn storyline_link_decision_and_storyline_round_trip_through_json() {
        let mut tracker = StorylineTracker::new(StorylineConfig::default());
        assert_new(tracker.link_cluster(rbi_day1_input()), 1);

        let update = StorylineInput {
            cluster_id: 71,
            headline: "Banks revise EMIs after RBI cut".to_string(),
            timestamp: T0 + DAY,
            centroid_vec: vec![0.9, 0.1, 0.0],
            entities: vec!["RBI".to_string(), "Bank EMIs".to_string()],
            geo_scope: geo_scope("IN", 0b1),
            parent_groups: vec!["grp_bank".to_string()],
            outlet_types: vec![OutletType::Business],
            verification_tier: VerificationTier::Verified,
            fact_texts: vec!["BMW loans move to 5.75 percent on 25 bps cut.".to_string()],
        };
        let decision = tracker.link_cluster(update);

        let decision_json = serde_json::to_string(&decision).expect("serialize decision");
        let decision_back: StorylineLinkDecision =
            serde_json::from_str(&decision_json).expect("deserialize decision");
        assert_eq!(decision_back, decision);
        assert!(decision_json.contains("LinkedToStoryline"));

        let storyline = tracker.get(1).expect("storyline 1").clone();
        let storyline_json = serde_json::to_string(&storyline).expect("serialize storyline");
        let storyline_back: Storyline =
            serde_json::from_str(&storyline_json).expect("deserialize storyline");
        assert_eq!(storyline_back, storyline);
        assert!(storyline_json.contains("NewGroundedFacts"));
    }

    #[test]
    fn storyline_input_from_cluster_preserves_metadata_and_fact_texts() {
        let cluster = EventCluster {
            cluster_id: 77,
            articles: vec![
                RawArticle {
                    article_id: RawArticle::compute_id("rbi_press", "https://example.test/rbi"),
                    source_id: "rbi_press".to_string(),
                    url: "https://example.test/rbi".to_string(),
                    lang: "en".to_string(),
                    published_at: T0,
                    title: "RBI rate cut 25 bps".to_string(),
                    body_text: "Repo rate cut to 6.00 percent.".to_string(),
                    citations: vec!["https://example.test/circular".to_string()],
                },
                RawArticle {
                    article_id: RawArticle::compute_id("bank_b", "https://example.test/bank"),
                    source_id: "bank_b".to_string(),
                    url: "https://example.test/bank".to_string(),
                    lang: "en".to_string(),
                    published_at: T0 + 100,
                    title: "EMI revision".to_string(),
                    body_text: "Home loan EMI now 5.75 percent.".to_string(),
                    citations: Vec::new(),
                },
            ],
            wire_collapsed_count: 0,
            parent_groups: vec!["grp_rbi_press".to_string()],
            outlet_types: vec![OutletType::OfficialPrimary],
            geo_scope: geo_scope("IN", 0b1),
            entities: vec!["RBI".to_string()],
            centroid_vec: vec![1.0, 0.0],
            last_material_update_at: T0,
        };

        let input = StorylineInput::from_cluster(
            &cluster,
            "RBI cuts rates".to_string(),
            VerificationTier::Verified,
        );

        assert_eq!(input.cluster_id, 77);
        assert_eq!(input.headline, "RBI cuts rates");
        assert_eq!(input.timestamp, T0);
        assert_eq!(input.centroid_vec, vec![1.0, 0.0]);
        assert_eq!(input.entities, vec!["RBI".to_string()]);
        assert_eq!(input.geo_scope, geo_scope("IN", 0b1));
        assert_eq!(input.parent_groups, vec!["grp_rbi_press".to_string()]);
        assert_eq!(input.outlet_types, vec![OutletType::OfficialPrimary]);
        assert_eq!(input.verification_tier, VerificationTier::Verified);
        assert!(input.fact_texts.iter().any(|t| t.contains("6.00")));
        assert!(input.fact_texts.iter().any(|t| t.contains("5.75")));
    }
}
