//! Milestone 1 Lane 4: Zero-copy `rkyv` `EditionSnapshot` handoff + Stage 04/05
//! ranking directly over archived bytes with `"Why #1?"` Glass-Box traces.

use std::fmt::{self, Write as _};
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rkyv::util::AlignedVec;
use serde::{Deserialize, Serialize};

use crate::ranking::{
    MAX_BLOCK_STORIES, MAX_GENERAL_BEAT_SHARE, MAX_SOURCE_NUDGES, MAX_TOPICS, UserProfileBin,
};
use crate::scoring::VerificationTier;

pub const SNAPSHOT_SCHEMA_VERSION: u32 = 2;

const TIER_VERIFIED: u8 = 0;
const TIER_DEVELOPING: u8 = 1;
const TIER_UNVERIFIED_CLAIM: u8 = 2;

/// Convert the archived numeric verification tier into a typed `VerificationTier`.
#[inline]
pub const fn verification_tier_from_u8(value: u8) -> Option<VerificationTier> {
    match value {
        TIER_VERIFIED => Some(VerificationTier::Verified),
        TIER_DEVELOPING => Some(VerificationTier::Developing),
        TIER_UNVERIFIED_CLAIM => Some(VerificationTier::UnverifiedClaim),
        _ => None,
    }
}

/// Convert a typed `VerificationTier` into the stable snapshot numeric encoding.
#[inline]
pub const fn verification_tier_to_u8(tier: VerificationTier) -> u8 {
    match tier {
        VerificationTier::Verified => TIER_VERIFIED,
        VerificationTier::Developing => TIER_DEVELOPING,
        VerificationTier::UnverifiedClaim => TIER_UNVERIFIED_CLAIM,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    Encode(String),
    Decode(String),
    InvalidFormat(String),
    Io(String),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encode(msg) => write!(f, "snapshot encode failed: {msg}"),
            Self::Decode(msg) => write!(f, "snapshot decode failed: {msg}"),
            Self::InvalidFormat(msg) => write!(f, "snapshot validation failed: {msg}"),
            Self::Io(msg) => write!(f, "snapshot I/O failed: {msg}"),
        }
    }
}

impl std::error::Error for SnapshotError {}

impl From<std::io::Error> for SnapshotError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct EditionSnapshot {
    pub schema_version: u32,
    pub edition_id: u64,
    pub generated_at_unix: i64,
    pub blocks: Vec<ZoomBlockSnapshot>,
}

#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct ZoomBlockSnapshot {
    pub block_id: String,
    pub label: String,
    pub geo_mask: u64,
    pub hot_plane: HotPlaneSnapshot,
    pub cards: Vec<CardSnapshot>,
}

/// Compact SoA vectors matching `openscroll_core::ranking::BlockHotPlane`.
#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct HotPlaneSnapshot {
    pub story_ids: Vec<u64>,
    pub s_obj: Vec<f32>,
    pub freshness: Vec<f32>,
    pub geo_mask: Vec<u64>,
    pub topic_id: Vec<u8>,
    pub controversy_id: Vec<u16>,
    pub emergency_flag: Vec<u8>,
    pub primary_source_slot: Vec<u8>,
    /// Flat `n * n` row-major pairwise cosine similarity `0..255` (`val / 255.0`).
    pub sim_u8: Vec<u8>,
}

#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct CardSnapshot {
    pub story_id: u64,
    pub headline_neutral: String,
    pub summary_60w: String,
    pub word_count: u16,
    /// `0 = Verified`, `1 = Developing`, `2 = UnverifiedClaim`.
    pub verification_tier: u8,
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
    pub sources: Vec<CardSourceSnapshot>,
    pub framing_perspectives: Vec<FramingPerspectiveSnapshot>,
    pub published_at_unix: i64,
    pub updated_at_unix: i64,
}

impl CardSnapshot {
    #[inline]
    pub const fn verification_tier(&self) -> Option<VerificationTier> {
        verification_tier_from_u8(self.verification_tier)
    }

    #[inline]
    pub fn set_verification_tier(&mut self, tier: VerificationTier) {
        self.verification_tier = verification_tier_to_u8(tier);
    }
}

#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct CardSourceSnapshot {
    pub source_id: String,
    pub source_name: String,
    pub parent_group: String,
    pub url: String,
}

/// Neutral multi-outlet framing perspective (ZERO Left/Right ideological labels).
#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct FramingPerspectiveSnapshot {
    pub outlet_name: String,
    pub focus_summary: String,
    pub source_url: String,
}

impl EditionSnapshot {
    pub fn to_aligned_bytes(&self) -> Result<AlignedVec<16>, SnapshotError> {
        let bytes: AlignedVec<16> = rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map_err(|err| SnapshotError::Encode(err.to_string()))?;
        Ok(bytes)
    }

    /// Write to a sibling temporary file, then atomically rename into place.
    pub fn write_atomic(&self, path: impl AsRef<Path>) -> Result<(), SnapshotError> {
        let path = path.as_ref();
        let bytes = self.to_aligned_bytes()?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("edition.rkyv");
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = parent.join(format!(
            ".{file_name}.tmp.{}.{nanos}",
            std::process::id()
        ));
        fs::write(&tmp_path, bytes.as_slice())?;
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(SnapshotError::Io(err.to_string()));
        }
        Ok(())
    }
}

/// Immutable validated snapshot owning `AlignedVec<16>` bytes.
///
/// Bytes are validated once at construction; subsequent reads are zero-copy.
pub struct LoadedEdition {
    bytes: AlignedVec<16>,
}

const _: () = assert!(core::mem::align_of::<ArchivedEditionSnapshot>() <= 16);

impl LoadedEdition {
    pub fn from_snapshot(snapshot: &EditionSnapshot) -> Result<Self, SnapshotError> {
        let bytes = snapshot.to_aligned_bytes()?;
        Self::from_aligned_bytes(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SnapshotError> {
        let mut aligned = AlignedVec::<16>::with_capacity(bytes.len());
        aligned.extend_from_slice(bytes);
        Self::from_aligned_bytes(aligned)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, SnapshotError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    fn from_aligned_bytes(bytes: AlignedVec<16>) -> Result<Self, SnapshotError> {
        let archived = rkyv::access::<ArchivedEditionSnapshot, rkyv::rancor::Error>(bytes.as_slice())
            .map_err(|err| SnapshotError::Decode(err.to_string()))?;
        validate_archived_edition(archived)?;
        Ok(Self { bytes })
    }

    /// O(1) zero-copy access to the archived snapshot root.
    pub fn archived(&self) -> &ArchivedEditionSnapshot {
        // SAFETY: `self.bytes` is an immutable `AlignedVec<16>` validated exactly once
        // via `rkyv::access::<ArchivedEditionSnapshot, rkyv::rancor::Error>` plus structural
        // invariant checks in `from_aligned_bytes`. No method mutates the backing bytes,
        // so the archived root and all of its archived references remain valid for `&self`.
        unsafe { rkyv::access_unchecked::<ArchivedEditionSnapshot>(self.bytes.as_slice()) }
    }
}

fn validate_archived_edition(archived: &ArchivedEditionSnapshot) -> Result<(), SnapshotError> {
    if archived.schema_version != SNAPSHOT_SCHEMA_VERSION {
        return Err(SnapshotError::InvalidFormat(format!(
            "unsupported schema_version {} (expected {})",
            archived.schema_version, SNAPSHOT_SCHEMA_VERSION
        )));
    }
    for block in archived.blocks.iter() {
        let block_id = block.block_id.as_str();
        let n = block.cards.len();
        if n > MAX_BLOCK_STORIES {
            return Err(SnapshotError::InvalidFormat(format!(
                "block '{block_id}' has {n} cards, exceeding MAX_BLOCK_STORIES={MAX_BLOCK_STORIES}"
            )));
        }
        let hp = &block.hot_plane;
        let arrays: [(&str, usize); 7] = [
            ("story_ids", hp.story_ids.len()),
            ("s_obj", hp.s_obj.len()),
            ("freshness", hp.freshness.len()),
            ("geo_mask", hp.geo_mask.len()),
            ("topic_id", hp.topic_id.len()),
            ("controversy_id", hp.controversy_id.len()),
            ("primary_source_slot", hp.primary_source_slot.len()),
        ];
        for (name, len) in arrays {
            if len != n {
                return Err(SnapshotError::InvalidFormat(format!(
                    "block '{block_id}' hot_plane.{name} length {len} != cards length {n}"
                )));
            }
        }
        if hp.emergency_flag.len() != n {
            return Err(SnapshotError::InvalidFormat(format!(
                "block '{block_id}' hot_plane.emergency_flag length {} != cards length {n}",
                hp.emergency_flag.len()
            )));
        }
        let expected_sim = n * n;
        if hp.sim_u8.len() != expected_sim {
            return Err(SnapshotError::InvalidFormat(format!(
                "block '{block_id}' hot_plane.sim_u8 length {} != n*n ({expected_sim})",
                hp.sim_u8.len()
            )));
        }
        for (i, card) in block.cards.iter().enumerate() {
            if card.verification_tier > TIER_UNVERIFIED_CLAIM {
                return Err(SnapshotError::InvalidFormat(format!(
                    "block '{block_id}' card index {i} has invalid verification_tier {}",
                    card.verification_tier
                )));
            }
            if hp.story_ids[i] != card.story_id {
                return Err(SnapshotError::InvalidFormat(format!(
                    "block '{block_id}' hot_plane.story_ids[{i}] {} != card story_id {}",
                    hp.story_ids[i], card.story_id
                )));
            }
            let hp_s_obj: f32 = hp.s_obj[i].into();
            let card_s_obj: f32 = card.s_obj.into();
            if !hp_s_obj.is_finite() || hp_s_obj.to_bits() != card_s_obj.to_bits() {
                return Err(SnapshotError::InvalidFormat(format!(
                    "block '{block_id}' hot_plane.s_obj[{i}] ({hp_s_obj}) != card.s_obj ({card_s_obj})"
                )));
            }
            let hp_fresh: f32 = hp.freshness[i].into();
            let card_fresh: f32 = card.freshness.into();
            if !hp_fresh.is_finite() || hp_fresh.to_bits() != card_fresh.to_bits() {
                return Err(SnapshotError::InvalidFormat(format!(
                    "block '{block_id}' hot_plane.freshness[{i}] ({hp_fresh}) != card.freshness ({card_fresh})"
                )));
            }
        }
    }
    Ok(())
}

/// A ranked slot over an archived Zoom Block carrying enough cached metadata for traces.
#[derive(Debug, Clone, Copy)]
pub struct RankedArchivedSlot {
    pub index: usize,
    pub story_id: u64,
    pub score: f32,
    pub pinned_emergency: bool,
    pub s_fit: f32,
    pub topic_id: u8,
    pub topic_mult: f32,
    pub base_role_fit: f32,
    pub source_nudge: f32,
    pub mmr_max_similarity: f32,
}

/// Runs the exact Stage 04/05 math from `ranking::rank_and_diversify` directly over the
/// archived hot plane with zero heap allocations inside the loop.
pub fn rank_archived_block(
    block: &ArchivedZoomBlockSnapshot,
    user: &UserProfileBin,
    user_geo_mask: u64,
    base_role_fit: &[f32; MAX_TOPICS],
    mmr_lambda: f32,
    max_slots: usize,
    out: &mut Vec<RankedArchivedSlot>,
) {
    out.clear();
    let n = block.cards.len().min(MAX_BLOCK_STORIES);
    if n == 0 || max_slots == 0 {
        return;
    }
    let hp = &block.hot_plane;
    if hp.story_ids.len() < n
        || hp.s_obj.len() < n
        || hp.freshness.len() < n
        || hp.geo_mask.len() < n
        || hp.topic_id.len() < n
        || hp.controversy_id.len() < n
        || hp.emergency_flag.len() < n
        || hp.primary_source_slot.len() < n
        || hp.sim_u8.len() < n * n
    {
        return;
    }

    let mut scores = [0.0f32; MAX_BLOCK_STORIES];
    let mut used = [false; MAX_BLOCK_STORIES];
    let mut s_fit_arr = [0.0f32; MAX_BLOCK_STORIES];
    let mut topic_mult_arr = [0.0f32; MAX_BLOCK_STORIES];
    let mut base_fit_arr = [0.0f32; MAX_BLOCK_STORIES];
    let mut source_nudge_arr = [0.0f32; MAX_BLOCK_STORIES];

    // Pass 1: score candidates & pin verified local safety emergencies first.
    for i in 0..n {
        let raw_topic = hp.topic_id[i];
        let t = (raw_topic as usize).min(MAX_TOPICS - 1);
        let mult = f32::from(user.topic_mults_q100[t]) / 100.0;
        let base_fit = base_role_fit[t];
        let fit = (base_fit * mult).clamp(0.0, 10.0);
        let s_obj: f32 = hp.s_obj[i].into();
        let freshness: f32 = hp.freshness[i].into();
        let source_slot = hp.primary_source_slot[i];
        let source_nudge = if (source_slot as usize) < MAX_SOURCE_NUDGES {
            (f32::from(user.source_nudges_q100[source_slot as usize]) / 100.0).clamp(-0.80, 0.80)
        } else {
            0.0
        };
        let score = (0.45 * s_obj + 0.35 * fit + 0.20 * (10.0 * freshness) + source_nudge)
            .clamp(0.0, 10.0);
        scores[i] = score;
        s_fit_arr[i] = fit;
        topic_mult_arr[i] = mult;
        base_fit_arr[i] = base_fit;
        source_nudge_arr[i] = source_nudge;

        let geo_mask: u64 = hp.geo_mask[i].into();
        if hp.emergency_flag[i] != 0
            && (geo_mask & user_geo_mask) != 0
            && out.len() < max_slots
        {
            used[i] = true;
            let story_id: u64 = hp.story_ids[i].into();
            out.push(RankedArchivedSlot {
                index: i,
                story_id,
                score,
                pinned_emergency: true,
                s_fit: fit,
                topic_id: raw_topic,
                topic_mult: mult,
                base_role_fit: base_fit,
                source_nudge,
                mmr_max_similarity: 0.0,
            });
        }
    }

    // Pass 2: greedy MMR with controversy ceiling (max 1 slot per non-zero controversy_id)
    // and a general-beat share ceiling (≤35%) with graceful backfill.
    let lam = mmr_lambda.clamp(0.0, 1.0);
    let mut topic_counts = [0usize; MAX_TOPICS];
    let topic_cap = if max_slots >= 4 {
        ((max_slots as f32) * MAX_GENERAL_BEAT_SHARE)
            .floor()
            .max(1.0) as usize
    } else {
        max_slots
    };
    'fill: while out.len() < max_slots {
        let mut selected: Option<(usize, f32)> = None;
        for enforce_topic_cap in [true, false] {
            let mut best_idx = None;
            let mut best_mmr = f32::NEG_INFINITY;
            let mut best_sim = 0.0f32;

            for i in 0..n {
                let s_obj: f32 = hp.s_obj[i].into();
                if used[i] || s_obj < 3.0 {
                    continue;
                }
                let t = (hp.topic_id[i] as usize).min(MAX_TOPICS - 1);
                if enforce_topic_cap && topic_counts[t] >= topic_cap {
                    continue;
                }
                let cid: u16 = hp.controversy_id[i].into();
                if cid != 0
                    && out.iter().any(|s| {
                        let other_cid: u16 = hp.controversy_id[s.index].into();
                        other_cid == cid
                    })
                {
                    continue;
                }

                let mut max_sim = 0.0f32;
                let row = i * n;
                for sel in out.iter() {
                    let s = f32::from(hp.sim_u8[row + sel.index]) / 255.0;
                    if s > max_sim {
                        max_sim = s;
                    }
                }

                let mmr = lam * (scores[i] * 0.1) - (1.0 - lam) * max_sim;
                if mmr > best_mmr {
                    best_mmr = mmr;
                    best_idx = Some(i);
                    best_sim = max_sim;
                }
            }

            if let Some(idx) = best_idx {
                selected = Some((idx, best_sim));
                break;
            }
        }

        match selected {
            Some((idx, best_sim)) => {
                used[idx] = true;
                let t = (hp.topic_id[idx] as usize).min(MAX_TOPICS - 1);
                topic_counts[t] += 1;
                let story_id: u64 = hp.story_ids[idx].into();
                out.push(RankedArchivedSlot {
                    index: idx,
                    story_id,
                    score: scores[idx],
                    pinned_emergency: false,
                    s_fit: s_fit_arr[idx],
                    topic_id: hp.topic_id[idx],
                    topic_mult: topic_mult_arr[idx],
                    base_role_fit: base_fit_arr[idx],
                    source_nudge: source_nudge_arr[idx],
                    mmr_max_similarity: best_sim,
                });
            }
            None => break 'fill,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhyRankedTrace {
    /// 1-indexed final rank within the Zoom Block.
    pub rank: usize,
    pub final_score: f32,
    pub s_obj: f32,
    pub obj_contribution: f32,
    pub s_fit: f32,
    pub fit_contribution: f32,
    pub freshness: f32,
    pub freshness_contribution: f32,
    pub topic_id: u8,
    pub topic_mult: f32,
    pub base_role_fit: f32,
    pub livelihood: f32,
    pub evidence: f32,
    pub breadth_norm: f32,
    pub parent_group_count: u16,
    pub wire_collapsed_count: u16,
    pub pinned_emergency: bool,
    pub source_nudge: f32,
    pub rumor_capped: bool,
    pub under_reported_boosted: bool,
    pub mmr_max_similarity: f32,
    pub explanation: String,
}

pub fn build_why_ranked_trace(
    rank: usize,
    slot: &RankedArchivedSlot,
    card: &ArchivedCardSnapshot,
) -> WhyRankedTrace {
    let s_obj: f32 = card.s_obj.into();
    let freshness: f32 = card.freshness.into();
    let livelihood: f32 = card.livelihood.into();
    let evidence: f32 = card.evidence.into();
    let breadth_norm: f32 = card.breadth_norm.into();
    let parent_group_count: u16 = card.parent_group_count.into();
    let wire_collapsed_count: u16 = card.wire_collapsed_count.into();
    let obj_contribution = 0.45 * s_obj;
    let fit_contribution = 0.35 * slot.s_fit;
    let freshness_contribution = 0.20 * 10.0 * freshness;

    let mut explanation = String::with_capacity(256);
    if slot.pinned_emergency {
        explanation.push_str(
            "Emergency pin: verified local safety emergency with matching user geography. ",
        );
    }
    let _ = write!(
        explanation,
        "Score {:.2} = 0.45×S_obj {:.2} ({:.2}) + 0.35×S_fit {:.2} ({:.2}, topic {} at {:.2}× with role fit {:.2}) + 0.20×(10×Fresh) {:.2} ({:.2}). {} independent parent group(s); {} syndicated wire copy/copies collapsed.",
        slot.score,
        s_obj,
        obj_contribution,
        slot.s_fit,
        fit_contribution,
        slot.topic_id,
        slot.topic_mult,
        slot.base_role_fit,
        freshness,
        freshness_contribution,
        parent_group_count,
        wire_collapsed_count
    );
    if slot.source_nudge.abs() > 1e-4 {
        let _ = write!(explanation, " Source nudge {:+.2}.", slot.source_nudge);
    }
    if card.rumor_capped {
        let _ = write!(
            explanation,
            " Rumor cap applied: evidence {:.2} < 3.5 caps S_obj at 4.50.",
            evidence
        );
    }
    if card.under_reported_boosted {
        explanation.push_str(
            " Under-reported local scoop escape hatch boosted normalized breadth.",
        );
    }
    if slot.mmr_max_similarity > 0.0 {
        let _ = write!(
            explanation,
            " MMR max similarity to earlier picks {:.2} (λ = 0.72).",
            slot.mmr_max_similarity
        );
    }

    WhyRankedTrace {
        rank,
        final_score: slot.score,
        s_obj,
        obj_contribution,
        s_fit: slot.s_fit,
        fit_contribution,
        freshness,
        freshness_contribution,
        topic_id: slot.topic_id,
        topic_mult: slot.topic_mult,
        base_role_fit: slot.base_role_fit,
        livelihood,
        evidence,
        breadth_norm,
        parent_group_count,
        wire_collapsed_count,
        pinned_emergency: slot.pinned_emergency,
        source_nudge: slot.source_nudge,
        rumor_capped: card.rumor_capped,
        under_reported_boosted: card.under_reported_boosted,
        mmr_max_similarity: slot.mmr_max_similarity,
        explanation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranking::{BlockHotPlane, NO_SOURCE_SLOT, RankedSlot, rank_and_diversify};
    use std::path::PathBuf;

    fn temp_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "openscroll-snapshot-{tag}-{}-{nanos}.rkyv",
            std::process::id()
        ))
    }

    fn sample_card(story_id: u64, tier: u8, s_obj: f32, freshness: f32) -> CardSnapshot {
        CardSnapshot {
            story_id,
            headline_neutral: format!("Neutral headline for story {story_id}"),
            summary_60w: format!("Sixty word neutral summary for story {story_id}."),
            word_count: 58,
            verification_tier: tier,
            evidence_gap: None,
            d_frame: 0.1,
            livelihood: 7.0,
            evidence: 7.0,
            breadth_norm: 6.0,
            s_obj,
            freshness,
            rumor_capped: false,
            under_reported_boosted: false,
            emergency_eligible: false,
            parent_group_count: 2,
            wire_collapsed_count: 1,
            primary_region: "Karnataka".to_string(),
            sources: vec![CardSourceSnapshot {
                source_id: "src-1".to_string(),
                source_name: "Local Daily".to_string(),
                parent_group: "Local Group".to_string(),
                url: "https://example.test/story".to_string(),
            }],
            framing_perspectives: Vec::new(),
            published_at_unix: 1_700_000_000,
            updated_at_unix: 1_700_000_100,
        }
    }

    fn sample_edition_from_cards(cards: Vec<CardSnapshot>) -> EditionSnapshot {
        let n = cards.len();
        let meta: Vec<(u64, u8, u16, u8)> = (0..n)
            .map(|i| {
                (
                    if i == 0 || i == 4 { 0b0001 } else { 0b0010 },
                    (i % 8) as u8,
                    if i == 1 || i == 2 { 7 } else { 0 },
                    if i == 4 { 1 } else { 0 },
                )
            })
            .collect();
        let mut hot_plane = HotPlaneSnapshot {
            story_ids: cards.iter().map(|c| c.story_id).collect(),
            s_obj: cards.iter().map(|c| c.s_obj).collect(),
            freshness: cards.iter().map(|c| c.freshness).collect(),
            geo_mask: meta.iter().map(|m| m.0).collect(),
            topic_id: meta.iter().map(|m| m.1).collect(),
            controversy_id: meta.iter().map(|m| m.2).collect(),
            emergency_flag: meta.iter().map(|m| m.3).collect(),
            primary_source_slot: vec![NO_SOURCE_SLOT; n],
            sim_u8: vec![0; n * n],
        };
        for i in 0..n {
            for j in 0..n {
                let sim = if i == j {
                    255
                } else if i == 1 && j == 2 || i == 2 && j == 1 {
                    240
                } else if meta[i].1 == meta[j].1 {
                    120
                } else {
                    30
                };
                hot_plane.sim_u8[i * n + j] = sim;
            }
        }
        EditionSnapshot {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            edition_id: 42,
            generated_at_unix: 1_700_000_500,
            blocks: vec![ZoomBlockSnapshot {
                block_id: "IN-KA-BLR".to_string(),
                label: "Bengaluru".to_string(),
                geo_mask: 0b0001,
                hot_plane,
                cards,
            }],
        }
    }

    #[test]
    fn zero_copy_round_trip_and_atomic_write_read() {
        let cards = vec![
            sample_card(100, 0, 8.4, 0.9),
            sample_card(101, 0, 7.8, 0.8),
            sample_card(102, 0, 7.5, 0.75),
            sample_card(103, 2, 4.5, 0.7),
            sample_card(104, 0, 6.2, 0.6),
        ];
        let snapshot = sample_edition_from_cards(cards);
        let bytes = snapshot.to_aligned_bytes().expect("encode");
        let loaded = LoadedEdition::from_bytes(bytes.as_slice()).expect("decode bytes");
        let archived = loaded.archived();
        assert_eq!(archived.schema_version, SNAPSHOT_SCHEMA_VERSION);
        assert_eq!(archived.edition_id, 42);
        assert_eq!(archived.blocks.len(), 1);
        let block = &archived.blocks[0];
        assert_eq!(block.block_id.as_str(), "IN-KA-BLR");
        assert_eq!(block.cards.len(), 5);
        assert_eq!(block.hot_plane.story_ids[0], 100);
        assert_eq!(block.cards[3].verification_tier, TIER_UNVERIFIED_CLAIM);
        assert_eq!(
            verification_tier_from_u8(block.cards[3].verification_tier),
            Some(VerificationTier::UnverifiedClaim)
        );

        let path = temp_path("atomic");
        snapshot.write_atomic(&path).expect("atomic write");
        let from_file = LoadedEdition::from_file(&path).expect("read file");
        assert_eq!(from_file.archived().edition_id, 42);
        // Row 1, column 2 in the 5×5 matrix is flat index 5 + 2 = 7.
        assert_eq!(from_file.archived().blocks[0].hot_plane.sim_u8[7], 240);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_corrupt_bytes_mismatched_soa_and_wrong_schema() {
        let cards = vec![sample_card(200, 0, 7.0, 0.8)];
        let snapshot = sample_edition_from_cards(cards);

        assert!(matches!(
            LoadedEdition::from_bytes(&[0xFF, 0x00, 0x01, 0x02, 0x03]),
            Err(SnapshotError::Decode(_))
        ));

        let mut wrong_schema = snapshot.clone();
        wrong_schema.schema_version = 99;
        assert!(matches!(
            LoadedEdition::from_snapshot(&wrong_schema),
            Err(SnapshotError::InvalidFormat(_))
        ));

        let mut bad_len = snapshot.clone();
        bad_len.blocks[0].hot_plane.s_obj.pop();
        assert!(matches!(
            LoadedEdition::from_snapshot(&bad_len),
            Err(SnapshotError::InvalidFormat(_))
        ));

        let mut bad_sim = snapshot.clone();
        bad_sim.blocks[0].hot_plane.sim_u8.push(0);
        assert!(matches!(
            LoadedEdition::from_snapshot(&bad_sim),
            Err(SnapshotError::InvalidFormat(_))
        ));

        let mut bad_source_slot = snapshot.clone();
        bad_source_slot.blocks[0].hot_plane.primary_source_slot.pop();
        assert!(matches!(
            LoadedEdition::from_snapshot(&bad_source_slot),
            Err(SnapshotError::InvalidFormat(_))
        ));

        let mut bad_score_drift = snapshot.clone();
        bad_score_drift.blocks[0].hot_plane.s_obj[0] = 9.9;
        assert!(matches!(
            LoadedEdition::from_snapshot(&bad_score_drift),
            Err(SnapshotError::InvalidFormat(_))
        ));

        let mut bad_tier = snapshot;
        bad_tier.blocks[0].cards[0].verification_tier = 9;
        assert!(matches!(
            LoadedEdition::from_snapshot(&bad_tier),
            Err(SnapshotError::InvalidFormat(_))
        ));
    }

    #[test]
    fn rank_archived_block_matches_reference_rank_and_diversify() {
        let cards = vec![
            sample_card(100, 0, 9.0, 0.90),
            sample_card(101, 0, 8.5, 0.88),
            sample_card(102, 0, 8.2, 0.85),
            sample_card(103, 0, 7.9, 0.80),
            sample_card(104, 0, 9.1, 0.86),
            sample_card(105, 0, 2.5, 0.95), // below 3.0 cutoff
            sample_card(106, 0, 8.8, 0.89), // duplicate topic 0 with 100
            sample_card(107, 0, 8.4, 0.87), // unique topic 7
        ];
        let mut snapshot = sample_edition_from_cards(cards);
        {
            let hp = &mut snapshot.blocks[0].hot_plane;
            hp.topic_id[6] = 0; // story 106 shares topic 0 with higher-scoring 100
            hp.primary_source_slot[2] = 2; // story 102 -> slot 2 (-0.20)
            hp.primary_source_slot[7] = 4; // story 107 -> slot 4 (+0.80)
        }
        let loaded = LoadedEdition::from_snapshot(&snapshot).expect("load");
        let block = &loaded.archived().blocks[0];

        let mut user = UserProfileBin::default();
        user.apply_private_feedback(1, -25, true);
        user.apply_source_nudge(2, -20);
        user.apply_source_nudge(4, 80);
        let role_fit = [7.5f32; MAX_TOPICS];

        let mut archived_out = Vec::with_capacity(8);
        rank_archived_block(
            block,
            &user,
            0b0001,
            &role_fit,
            0.72,
            5,
            &mut archived_out,
        );

        let hp = &block.hot_plane;
        let n = block.cards.len();
        let mut plane = BlockHotPlane {
            len: n,
            ..BlockHotPlane::default()
        };
        for i in 0..n {
            plane.story_ids[i] = hp.story_ids[i].into();
            plane.s_obj[i] = hp.s_obj[i].into();
            plane.freshness[i] = hp.freshness[i].into();
            plane.geo_mask[i] = hp.geo_mask[i].into();
            plane.topic_id[i] = hp.topic_id[i];
            plane.controversy_id[i] = hp.controversy_id[i].into();
            plane.emergency_flag[i] = hp.emergency_flag[i];
            plane.primary_source_slot[i] = hp.primary_source_slot[i];
            for j in 0..n {
                plane.sim_u8[i * MAX_BLOCK_STORIES + j] = hp.sim_u8[i * n + j];
            }
        }
        let mut ref_out = Vec::with_capacity(8);
        rank_and_diversify(&plane, &user, 0b0001, &role_fit, 0.72, 5, &mut ref_out);

        assert_eq!(archived_out.len(), ref_out.len());
        for (a, b) in archived_out.iter().zip(ref_out.iter()) {
            let RankedSlot {
                index,
                story_id,
                score,
                pinned_emergency,
            } = *b;
            assert_eq!(a.index, index);
            assert_eq!(a.story_id, story_id);
            assert_eq!(a.pinned_emergency, pinned_emergency);
            assert!((a.score - score).abs() < 1e-6);
        }
        // Emergency story 104 pinned #1; controversy duplicate story 101 excluded.
        assert_eq!(archived_out[0].story_id, 104);
        assert!(archived_out[0].pinned_emergency);
        assert!(archived_out.iter().all(|s| s.story_id != 101));
        assert!(archived_out.iter().all(|s| s.story_id != 105));
        // 35% general-beat ceiling (max_slots=5 -> cap=1): story 106 shares topic 0
        // with higher-scoring 100 and is skipped, while 100, 102, 107 are selected.
        let slot_100 = archived_out
            .iter()
            .find(|s| s.story_id == 100)
            .expect("story 100 selected");
        let slot_102 = archived_out
            .iter()
            .find(|s| s.story_id == 102)
            .expect("story 102 selected");
        let slot_107 = archived_out
            .iter()
            .find(|s| s.story_id == 107)
            .expect("story 107 selected");
        assert!(archived_out.iter().all(|s| s.story_id != 106));
        assert!((slot_102.source_nudge + 0.20).abs() < 1e-6);
        assert!((slot_107.source_nudge - 0.80).abs() < 1e-6);
        assert!((slot_100.source_nudge).abs() < 1e-6);

        let card = &block.cards[archived_out[0].index];
        let trace = build_why_ranked_trace(1, &archived_out[0], card);
        assert_eq!(trace.rank, 1);
        assert!(trace.pinned_emergency);
        assert!((trace.obj_contribution - 0.45 * trace.s_obj).abs() < 1e-6);
        assert!((trace.fit_contribution - 0.35 * trace.s_fit).abs() < 1e-6);
        assert!((trace.freshness_contribution - 2.0 * trace.freshness).abs() < 1e-6);
        assert!(trace.explanation.contains("Emergency pin"));

        let trace_102 = build_why_ranked_trace(
            archived_out.iter().position(|s| s.story_id == 102).unwrap() + 1,
            slot_102,
            &block.cards[slot_102.index],
        );
        assert!((trace_102.source_nudge + 0.20).abs() < 1e-6);
        assert!(trace_102.explanation.contains("Source nudge -0.20"));

        let trace_107 = build_why_ranked_trace(
            archived_out.iter().position(|s| s.story_id == 107).unwrap() + 1,
            slot_107,
            &block.cards[slot_107.index],
        );
        assert!((trace_107.source_nudge - 0.80).abs() < 1e-6);
        assert!(trace_107.explanation.contains("Source nudge +0.80"));
    }
}
