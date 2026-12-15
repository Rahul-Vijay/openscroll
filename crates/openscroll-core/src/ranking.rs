//! Stages 04 & 05: Cache-friendly Structure-of-Arrays (SoA) hot plane,
//! 128-byte packed UserProfileBin (10M users ≈ 1.28 GB), bitmask Zoom Stack,
//! clamped private multipliers (∇_global = 0), and L1-cached u8 MMR re-ranker.

pub const MAX_BLOCK_STORIES: usize = 128;
pub const MAX_TOPICS: usize = 64;
pub const MAX_SOURCE_NUDGES: usize = 12;
pub const USER_PROFILE_BIN_BYTES: usize = 128;

/// Fixed 128-byte user profile designed for zero-copy LMDB/redb mmap storage.
/// `10,000,000 users × 128 bytes = 1.28 GB`.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserProfileBin {
    pub user_id: u64,
    /// Ordered Zoom-Stack geographic bitmasks (e.g. City → State → Country → SEA → World).
    pub zoom_masks: [u64; 5],
    /// Private topic multipliers quantized as `value * 100` (e.g. 100 = 1.00×, clamped [30..180] for essential beats).
    pub topic_mults_q100: [u8; MAX_TOPICS],
    /// Private source nudges quantized as `value * 100` (clamped [-80..+80]).
    pub source_nudges_q100: [i8; MAX_SOURCE_NUDGES],
    pub persona_id: u16,
    pub lang_id: u16,
}

const _: () = assert!(core::mem::size_of::<UserProfileBin>() == USER_PROFILE_BIN_BYTES);

impl Default for UserProfileBin {
    fn default() -> Self {
        Self {
            user_id: 0,
            zoom_masks: [0; 5],
            topic_mults_q100: [100; MAX_TOPICS],
            source_nudges_q100: [0; MAX_SOURCE_NUDGES],
            persona_id: 0,
            lang_id: 0,
        }
    }
}

impl UserProfileBin {
    /// Update private topic multiplier strictly inside user's own sandbox (`∇_global = 0`).
    #[inline]
    pub fn apply_private_feedback(&mut self, topic_idx: usize, delta_q100: i16, essential: bool) {
        if topic_idx >= MAX_TOPICS {
            return;
        }
        let min_q: i16 = if essential { 30 } else { 0 };
        let cur = i16::from(self.topic_mults_q100[topic_idx]);
        self.topic_mults_q100[topic_idx] = cur.saturating_add(delta_q100).clamp(min_q, 180) as u8;
    }

    /// Update private outlet/source nudge strictly inside user's own sandbox (`∇_global = 0`).
    /// Clamped to `[-80, +80]` (`±0.80×`); out-of-range slots are a safe no-op.
    #[inline]
    pub fn apply_source_nudge(&mut self, source_slot: usize, delta_q100: i16) {
        if source_slot >= MAX_SOURCE_NUDGES {
            return;
        }
        let cur = i16::from(self.source_nudges_q100[source_slot]);
        self.source_nudges_q100[source_slot] = cur.saturating_add(delta_q100).clamp(-80, 80) as i8;
    }

    /// Zero-allocation portable little-endian codec: packs exactly 128 bytes onto the stack.
    #[inline]
    pub fn to_le_bytes(&self) -> [u8; USER_PROFILE_BIN_BYTES] {
        let mut out = [0u8; USER_PROFILE_BIN_BYTES];
        out[..8].copy_from_slice(&self.user_id.to_le_bytes());
        let mut offset = 8;
        for mask in &self.zoom_masks {
            out[offset..offset + 8].copy_from_slice(&mask.to_le_bytes());
            offset += 8;
        }
        out[offset..offset + MAX_TOPICS].copy_from_slice(&self.topic_mults_q100);
        offset += MAX_TOPICS;
        for (dst, src) in out[offset..offset + MAX_SOURCE_NUDGES]
            .iter_mut()
            .zip(self.source_nudges_q100.iter())
        {
            *dst = *src as u8;
        }
        offset += MAX_SOURCE_NUDGES;
        out[offset..offset + 2].copy_from_slice(&self.persona_id.to_le_bytes());
        offset += 2;
        out[offset..offset + 2].copy_from_slice(&self.lang_id.to_le_bytes());
        out
    }

    /// Zero-allocation stack decode of a 128-byte little-endian record.
    #[inline]
    pub fn from_le_bytes(bytes: &[u8; USER_PROFILE_BIN_BYTES]) -> Self {
        let mut uid_raw = [0u8; 8];
        uid_raw.copy_from_slice(&bytes[..8]);
        let user_id = u64::from_le_bytes(uid_raw);

        let mut zoom_masks = [0u64; 5];
        let mut offset = 8;
        for mask in &mut zoom_masks {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(&bytes[offset..offset + 8]);
            *mask = u64::from_le_bytes(raw);
            offset += 8;
        }

        let mut topic_mults_q100 = [0u8; MAX_TOPICS];
        topic_mults_q100.copy_from_slice(&bytes[offset..offset + MAX_TOPICS]);
        offset += MAX_TOPICS;

        let mut source_nudges_q100 = [0i8; MAX_SOURCE_NUDGES];
        for (i, slot) in source_nudges_q100.iter_mut().enumerate() {
            *slot = bytes[offset + i] as i8;
        }
        offset += MAX_SOURCE_NUDGES;

        let persona_id = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
        let lang_id = u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]);

        Self {
            user_id,
            zoom_masks,
            topic_mults_q100,
            source_nudges_q100,
            persona_id,
            lang_id,
        }
    }

    /// Decode a borrowed LMDB/mmapped slice straight onto the stack, rejecting bad lengths.
    #[inline]
    pub fn from_slice(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != USER_PROFILE_BIN_BYTES {
            return None;
        }
        let raw: &[u8; USER_PROFILE_BIN_BYTES] = bytes.try_into().ok()?;
        Some(Self::from_le_bytes(raw))
    }
}

/// Structure-of-Arrays (SoA) hot numeric plane for a single Zoom Block (≤128 stories).
/// Pairwise similarity matrix is `128 × 128 × 1 B = 16 KB` (fits in L1 data cache).
pub struct BlockHotPlane {
    pub len: usize,
    pub story_ids: [u64; MAX_BLOCK_STORIES],
    pub s_obj: [f32; MAX_BLOCK_STORIES],
    pub freshness: [f32; MAX_BLOCK_STORIES],
    pub geo_mask: [u64; MAX_BLOCK_STORIES],
    pub topic_id: [u8; MAX_BLOCK_STORIES],
    pub controversy_id: [u16; MAX_BLOCK_STORIES],
    pub emergency_flag: [u8; MAX_BLOCK_STORIES],
    /// Quantized pairwise cosine similarity `0..255` (`val / 255.0`).
    pub sim_u8: Box<[u8; MAX_BLOCK_STORIES * MAX_BLOCK_STORIES]>,
}

impl Default for BlockHotPlane {
    fn default() -> Self {
        Self {
            len: 0,
            story_ids: [0; MAX_BLOCK_STORIES],
            s_obj: [0.0; MAX_BLOCK_STORIES],
            freshness: [0.0; MAX_BLOCK_STORIES],
            geo_mask: [0; MAX_BLOCK_STORIES],
            topic_id: [0; MAX_BLOCK_STORIES],
            controversy_id: [0; MAX_BLOCK_STORIES],
            emergency_flag: [0; MAX_BLOCK_STORIES],
            sim_u8: Box::new([0u8; MAX_BLOCK_STORIES * MAX_BLOCK_STORIES]),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RankedSlot {
    pub index: usize,
    pub story_id: u64,
    pub score: f32,
    pub pinned_emergency: bool,
}

/// Runs Stage 04 (`0.45 Obj + 0.35 Fit + 0.20 Fresh`) and Stage 05 (L1-cached `u8` MMR +
/// controversy cap + verified local emergency pin) with zero heap allocations inside the loop.
pub fn rank_and_diversify(
    plane: &BlockHotPlane,
    user: &UserProfileBin,
    user_geo_mask: u64,
    base_role_fit: &[f32; MAX_TOPICS],
    mmr_lambda: f32,
    max_slots: usize,
    out: &mut Vec<RankedSlot>,
) {
    out.clear();
    let n = plane.len.min(MAX_BLOCK_STORIES);
    if n == 0 || max_slots == 0 {
        return;
    }

    let mut scores = [0.0f32; MAX_BLOCK_STORIES];
    let mut used = [false; MAX_BLOCK_STORIES];

    // Pass 1: score candidates & pin verified local safety emergencies first.
    for i in 0..n {
        let t = (plane.topic_id[i] as usize).min(MAX_TOPICS - 1);
        let mult = f32::from(user.topic_mults_q100[t]) / 100.0;
        let fit = (base_role_fit[t] * mult).clamp(0.0, 10.0);
        let score = 0.45 * plane.s_obj[i] + 0.35 * fit + 0.20 * (10.0 * plane.freshness[i]);
        scores[i] = score;

        if plane.emergency_flag[i] != 0
            && (plane.geo_mask[i] & user_geo_mask) != 0
            && out.len() < max_slots
        {
            used[i] = true;
            out.push(RankedSlot {
                index: i,
                story_id: plane.story_ids[i],
                score,
                pinned_emergency: true,
            });
        }
    }

    // Pass 2: greedy MMR with controversy ceiling (max 1 slot per non-zero controversy_id).
    let lam = mmr_lambda.clamp(0.0, 1.0);
    while out.len() < max_slots {
        let mut best_idx = None;
        let mut best_mmr = f32::NEG_INFINITY;

        for i in 0..n {
            if used[i] || plane.s_obj[i] < 3.0 {
                continue;
            }
            let cid = plane.controversy_id[i];
            if cid != 0 && out.iter().any(|s| plane.controversy_id[s.index] == cid) {
                continue;
            }

            let mut max_sim = 0.0f32;
            let row = i * MAX_BLOCK_STORIES;
            for sel in out.iter() {
                let s = f32::from(plane.sim_u8[row + sel.index]) / 255.0;
                if s > max_sim {
                    max_sim = s;
                }
            }

            let mmr = lam * (scores[i] * 0.1) - (1.0 - lam) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_idx = Some(i);
            }
        }

        match best_idx {
            Some(idx) => {
                used[idx] = true;
                out.push(RankedSlot {
                    index: idx,
                    story_id: plane.story_ids[idx],
                    score: scores[idx],
                    pinned_emergency: false,
                });
            }
            None => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmr_and_controversy_cap_prevent_duplicate_stacking_and_pin_emergency() {
        let mut plane = BlockHotPlane {
            len: 4,
            ..BlockHotPlane::default()
        };
        // 0: High-score policy bill (controversy 7)
        plane.story_ids[0] = 100;
        plane.s_obj[0] = 9.2;
        plane.freshness[0] = 0.92;
        plane.topic_id[0] = 1;
        plane.controversy_id[0] = 7;

        // 1: Redundant walkout on same bill (controversy 7, sim=0.90)
        plane.story_ids[1] = 101;
        plane.s_obj[1] = 8.4;
        plane.freshness[1] = 0.90;
        plane.topic_id[1] = 1;
        plane.controversy_id[1] = 7;
        plane.sim_u8[1] = 230;
        plane.sim_u8[MAX_BLOCK_STORIES] = 230;

        // 2: Distinct economy story
        plane.story_ids[2] = 102;
        plane.s_obj[2] = 8.1;
        plane.freshness[2] = 0.85;
        plane.topic_id[2] = 2;

        // 3: Verified local flood emergency matching user geo bit 1
        plane.story_ids[3] = 103;
        plane.s_obj[3] = 9.1;
        plane.freshness[3] = 0.80;
        plane.geo_mask[3] = 0b0001;
        plane.emergency_flag[3] = 1;

        let mut user = UserProfileBin::default();
        user.apply_private_feedback(1, -200, true); // essential topic clamped at 30 (0.30x)
        assert_eq!(user.topic_mults_q100[1], 30);

        let role_fit = [7.0f32; MAX_TOPICS];
        let mut out = Vec::with_capacity(4);
        rank_and_diversify(&plane, &user, 0b0001, &role_fit, 0.72, 3, &mut out);

        assert_eq!(out.len(), 3);
        assert_eq!(out[0].story_id, 103); // local safety emergency pinned #1
        assert!(out[0].pinned_emergency);
        // Story 101 must be excluded because controversy_id 7 already filled
        assert!(out.iter().all(|s| s.story_id != 101));
    }

    #[test]
    fn user_profile_bin_le_codec_round_trip_and_length_rejection() {
        let mut profile = UserProfileBin {
            user_id: 0x0123_4567_89AB_CDEF,
            zoom_masks: [
                0x1111_2222_3333_4444,
                0x5555_6666_7777_8888,
                0x9999_AAAA_BBBB_CCCC,
                0xDDDD_EEEE_FFFF_0001,
                0x0203_0405_0607_0809,
            ],
            persona_id: 0xBEEF,
            lang_id: 0xCAFE,
            ..UserProfileBin::default()
        };
        profile.topic_mults_q100[0] = 30;
        profile.topic_mults_q100[7] = 180;
        profile.topic_mults_q100[63] = 123;
        profile.source_nudges_q100[0] = -80;
        profile.source_nudges_q100[11] = 80;

        let encoded: [u8; USER_PROFILE_BIN_BYTES] = profile.to_le_bytes();
        assert_eq!(encoded.len(), 128);
        let decoded = UserProfileBin::from_le_bytes(&encoded);
        assert_eq!(decoded, profile);

        let via_slice = UserProfileBin::from_slice(&encoded).expect("exact 128-byte slice decodes");
        assert_eq!(via_slice, profile);

        assert!(UserProfileBin::from_slice(&encoded[..127]).is_none());
        assert!(UserProfileBin::from_slice(&[]).is_none());
        let mut oversized = [0u8; USER_PROFILE_BIN_BYTES + 1];
        oversized[..USER_PROFILE_BIN_BYTES].copy_from_slice(&encoded);
        assert!(UserProfileBin::from_slice(&oversized).is_none());
    }

    #[test]
    fn apply_feedback_and_nudge_saturate_on_i16_extremes() {
        let mut profile = UserProfileBin::default();
        profile.apply_private_feedback(0, i16::MAX, true);
        assert_eq!(profile.topic_mults_q100[0], 180);
        profile.apply_private_feedback(0, i16::MIN, true);
        assert_eq!(profile.topic_mults_q100[0], 30);

        profile.apply_private_feedback(1, i16::MAX, false);
        assert_eq!(profile.topic_mults_q100[1], 180);
        profile.apply_private_feedback(1, i16::MIN, false);
        assert_eq!(profile.topic_mults_q100[1], 0);

        profile.apply_source_nudge(0, i16::MAX);
        assert_eq!(profile.source_nudges_q100[0], 80);
        profile.apply_source_nudge(0, i16::MIN);
        assert_eq!(profile.source_nudges_q100[0], -80);
    }

    #[test]
    fn apply_source_nudge_clamps_to_pm_80_and_ignores_bad_slot() {
        let mut profile = UserProfileBin::default();
        profile.apply_source_nudge(0, 125);
        assert_eq!(profile.source_nudges_q100[0], 80);
        profile.apply_source_nudge(0, -300);
        assert_eq!(profile.source_nudges_q100[0], -80);
        profile.apply_source_nudge(11, 30);
        profile.apply_source_nudge(11, 30);
        assert_eq!(profile.source_nudges_q100[11], 60);
        profile.apply_source_nudge(11, 30);
        assert_eq!(profile.source_nudges_q100[11], 80);
        let snapshot = profile;
        profile.apply_source_nudge(MAX_SOURCE_NUDGES, 50);
        profile.apply_source_nudge(usize::MAX, -50);
        assert_eq!(profile, snapshot);
    }
}
