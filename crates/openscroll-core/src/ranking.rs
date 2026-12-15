//! Stages 04 & 05: Cache-friendly Structure-of-Arrays (SoA) hot plane,
//! 128-byte packed UserProfileBin (10M users ≈ 1.28 GB), bitmask Zoom Stack,
//! clamped private multipliers (∇_global = 0), and L1-cached u8 MMR re-ranker.

pub const MAX_BLOCK_STORIES: usize = 128;
pub const MAX_TOPICS: usize = 64;

/// Fixed 128-byte user profile designed for zero-copy LMDB/redb mmap storage.
/// `10,000,000 users × 128 bytes = 1.28 GB`.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct UserProfileBin {
    pub user_id: u64,
    /// Ordered Zoom-Stack geographic bitmasks (e.g. City → State → Country → SEA → World).
    pub zoom_masks: [u64; 5],
    /// Private topic multipliers quantized as `value * 100` (e.g. 100 = 1.00×, clamped [30..180] for essential beats).
    pub topic_mults_q100: [u8; MAX_TOPICS],
    /// Private source nudges quantized as `value * 100` (clamped [-80..+80]).
    pub source_nudges_q100: [i8; 12],
    pub persona_id: u16,
    pub lang_id: u16,
}

const _: () = assert!(core::mem::size_of::<UserProfileBin>() == 128);

impl Default for UserProfileBin {
    fn default() -> Self {
        Self {
            user_id: 0,
            zoom_masks: [0; 5],
            topic_mults_q100: [100; MAX_TOPICS],
            source_nudges_q100: [0; 12],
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
        self.topic_mults_q100[topic_idx] = (cur + delta_q100).clamp(min_q, 180) as u8;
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
}
