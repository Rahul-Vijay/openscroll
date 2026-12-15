//! Stage 02: Ideology-blind objective story scoring with Action-vs.-Talk dampening,
//! cross-camp bridging, regional media-density normalization, rumor ceiling, and
//! under-reported local scoop escape hatch.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionClass {
    /// Law passed, rate/tax changed, verdict issued, outage, disaster, layoffs.
    Enacted,
    /// Bill tabled, draft regulator circular, formal probe opened.
    FormalProposal,
    /// Rally speech, political insult, viral tweet feud, uncorroborated statement.
    TalkOrReaction,
}

impl ActionClass {
    #[inline]
    pub const fn multiplier(self) -> f32 {
        match self {
            Self::Enacted => 1.00,
            Self::FormalProposal => 0.60,
            Self::TalkOrReaction => 0.15,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutletType {
    OfficialPrimary,
    RegionalLocal,
    Independent,
    Business,
    RegionalSea,
    NationalDaily,
    Wire,
    NationalTv,
}

impl OutletType {
    #[inline]
    pub const fn weight_bonus(self) -> f32 {
        match self {
            Self::OfficialPrimary => 1.25,
            Self::RegionalLocal | Self::Independent => 1.15,
            Self::Business | Self::RegionalSea => 1.10,
            Self::NationalDaily | Self::Wire => 1.00,
            Self::NationalTv => 0.90,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VerificationTier {
    Verified,
    Developing,
    UnverifiedClaim,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ScoringParams {
    pub w_livelihood: f32,
    pub w_evidence: f32,
    pub w_breadth: f32,
    pub camp_corr_penalty: f32,
    pub region_density_k: f32,
    pub rumor_evidence_cutoff: f32,
    pub rumor_ceiling: f32,
    pub escape_hatch_floor: f32,
}

impl Default for ScoringParams {
    fn default() -> Self {
        Self {
            w_livelihood: 0.40,
            w_evidence: 0.30,
            w_breadth: 0.30,
            camp_corr_penalty: 0.60,
            region_density_k: 0.35,
            rumor_evidence_cutoff: 3.5,
            rumor_ceiling: 4.5,
            escape_hatch_floor: 6.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterScoreInput {
    pub domain_score: f32,
    pub population_scale: f32,
    pub action_class: ActionClass,
    pub evidence_score: f32,
    pub parent_group_types: Vec<OutletType>,
    /// Intra-camp correlation `ρ ∈ [0.0, 1.0]` (0 = diverse independent groups, 1 = same partisan camp).
    pub camp_correlation_rho: f32,
    /// Number of vetted outlets registered in this story's geographic region.
    pub region_vetted_count: u32,
    /// Hours since last verified material factual update.
    pub hours_since_material_update: f32,
    pub gravity_half_life_hours: f32,
    pub gravity_exponent: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveScore {
    pub s_obj: f32,
    pub livelihood: f32,
    pub evidence: f32,
    pub breadth_norm: f32,
    pub freshness: f32,
    pub verification_tier: VerificationTier,
    pub rumor_capped: bool,
    pub under_reported_boosted: bool,
    pub emergency_eligible: bool,
}

pub fn score_cluster(input: &ClusterScoreInput, p: &ScoringParams) -> ObjectiveScore {
    let raw_l = (0.55 * input.domain_score + 0.45 * input.population_scale).clamp(0.0, 10.0);
    let livelihood = raw_l * input.action_class.multiplier();
    let evidence = input.evidence_score.clamp(0.0, 10.0);

    let rho = input.camp_correlation_rho.clamp(0.0, 1.0);
    let camp_factor = (1.0 - p.camp_corr_penalty * rho).max(0.10);
    let b_eff: f32 = input
        .parent_group_types
        .iter()
        .map(|t| camp_factor * t.weight_bonus())
        .sum();

    let denom = (1.0 + (p.region_density_k * input.region_vetted_count as f32).max(3.0)).ln();
    let mut breadth_norm = 10.0 * ((1.0 + b_eff).ln() / denom).clamp(0.0, 1.0);

    let mut under_reported_boosted = false;
    if livelihood >= 7.0 && evidence >= 7.0 && input.parent_group_types.len() <= 2 {
        if breadth_norm < p.escape_hatch_floor {
            breadth_norm = p.escape_hatch_floor;
        }
        under_reported_boosted = true;
    }

    let mut s_obj =
        p.w_livelihood * livelihood + p.w_evidence * evidence + p.w_breadth * breadth_norm;

    let mut rumor_capped = false;
    if evidence < p.rumor_evidence_cutoff && s_obj > p.rumor_ceiling {
        s_obj = p.rumor_ceiling;
        rumor_capped = true;
    }

    let verification_tier = if evidence < p.rumor_evidence_cutoff {
        VerificationTier::UnverifiedClaim
    } else if input.parent_group_types.len() >= 2
        || input
            .parent_group_types
            .contains(&OutletType::OfficialPrimary)
    {
        VerificationTier::Verified
    } else {
        VerificationTier::Developing
    };

    let h = input.gravity_half_life_hours.max(0.5);
    let dt = input.hours_since_material_update.max(0.0);
    let freshness = (1.0 / (1.0 + dt / h).powf(input.gravity_exponent)).clamp(0.0, 1.0);

    ObjectiveScore {
        s_obj,
        livelihood,
        evidence,
        breadth_norm,
        freshness,
        verification_tier,
        rumor_capped,
        under_reported_boosted,
        emergency_eligible: livelihood >= 9.0 && evidence >= 8.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partisan_talk_blitz_is_crushed_while_assam_local_flood_surfaces() {
        let params = ScoringParams::default();

        let partisan_blitz = ClusterScoreInput {
            domain_score: 5.5,
            population_scale: 5.5,
            action_class: ActionClass::TalkOrReaction,
            evidence_score: 2.5,
            parent_group_types: vec![OutletType::NationalTv, OutletType::NationalTv],
            camp_correlation_rho: 0.92,
            region_vetted_count: 24,
            hours_since_material_update: 1.0,
            gravity_half_life_hours: 8.0,
            gravity_exponent: 1.5,
        };

        let assam_flood = ClusterScoreInput {
            domain_score: 9.5,
            population_scale: 8.8,
            action_class: ActionClass::Enacted,
            evidence_score: 8.8,
            parent_group_types: vec![OutletType::RegionalLocal, OutletType::OfficialPrimary],
            camp_correlation_rho: 0.05,
            region_vetted_count: 3,
            hours_since_material_update: 1.5,
            gravity_half_life_hours: 8.0,
            gravity_exponent: 1.5,
        };

        let blitz_score = score_cluster(&partisan_blitz, &params);
        let flood_score = score_cluster(&assam_flood, &params);

        assert!(blitz_score.s_obj < 3.0);
        assert_eq!(blitz_score.verification_tier, VerificationTier::UnverifiedClaim);
        assert!(flood_score.s_obj > 8.5);
        assert!(flood_score.under_reported_boosted);
        assert!(flood_score.emergency_eligible);
    }

    #[test]
    fn unverified_claim_protest_hits_rumor_ceiling() {
        let params = ScoringParams::default();
        let protest = ClusterScoreInput {
            domain_score: 7.0,
            population_scale: 7.0,
            action_class: ActionClass::FormalProposal,
            evidence_score: 3.1,
            parent_group_types: vec![
                OutletType::NationalDaily,
                OutletType::NationalDaily,
                OutletType::RegionalLocal,
                OutletType::Wire,
                OutletType::Independent,
            ],
            camp_correlation_rho: 0.55,
            region_vetted_count: 24,
            hours_since_material_update: 2.0,
            gravity_half_life_hours: 8.0,
            gravity_exponent: 1.3,
        };

        let res = score_cluster(&protest, &params);
        assert!(res.rumor_capped);
        assert!((res.s_obj - 4.5).abs() < 1e-5);
        assert_eq!(res.verification_tier, VerificationTier::UnverifiedClaim);
    }
}
