//! Realistic starter `EditionSnapshot` exercising every Stage 02–05 invariant:
//! emergency pin, multi-outlet framing divergence, controversy cap, rumor cap.

use openscroll_core::ranking::NO_SOURCE_SLOT;
use openscroll_core::scoring::VerificationTier;
use openscroll_core::snapshot::{
    CardSnapshot, CardSourceSnapshot, EditionSnapshot, FramingPerspectiveSnapshot,
    HotPlaneSnapshot, SNAPSHOT_SCHEMA_VERSION, ZoomBlockSnapshot, verification_tier_to_u8,
};

pub const GEO_BLR: u64 = 1 << 0;
pub const GEO_IN: u64 = 1 << 1;
pub const GEO_SEA: u64 = 1 << 2;

const GENERATED_AT_UNIX: i64 = 1_766_000_000;

struct CardSpec {
    card: CardSnapshot,
    geo_mask: u64,
    topic_id: u8,
    controversy_id: u16,
    emergency_flag: u8,
}

fn source(source_id: &str, source_name: &str, parent_group: &str, url: &str) -> CardSourceSnapshot {
    CardSourceSnapshot {
        source_id: source_id.to_string(),
        source_name: source_name.to_string(),
        parent_group: parent_group.to_string(),
        url: url.to_string(),
    }
}

fn perspective(outlet_name: &str, focus_summary: &str, source_url: &str) -> FramingPerspectiveSnapshot {
    FramingPerspectiveSnapshot {
        outlet_name: outlet_name.to_string(),
        focus_summary: focus_summary.to_string(),
        source_url: source_url.to_string(),
    }
}

struct CardInput<'a> {
    story_id: u64,
    headline_neutral: &'a str,
    summary_60w: &'a str,
    tier: VerificationTier,
    evidence_gap: Option<&'a str>,
    d_frame: f32,
    livelihood: f32,
    evidence: f32,
    breadth_norm: f32,
    s_obj: f32,
    freshness: f32,
    rumor_capped: bool,
    under_reported_boosted: bool,
    emergency_eligible: bool,
    parent_group_count: u16,
    wire_collapsed_count: u16,
    primary_region: &'a str,
    sources: Vec<CardSourceSnapshot>,
    framing_perspectives: Vec<FramingPerspectiveSnapshot>,
}

fn card(input: CardInput<'_>) -> CardSnapshot {
    let word_count = input.summary_60w.split_whitespace().count() as u16;
    CardSnapshot {
        story_id: input.story_id,
        headline_neutral: input.headline_neutral.to_string(),
        summary_60w: input.summary_60w.to_string(),
        word_count,
        verification_tier: verification_tier_to_u8(input.tier),
        evidence_gap: input.evidence_gap.map(str::to_string),
        d_frame: input.d_frame,
        livelihood: input.livelihood,
        evidence: input.evidence,
        breadth_norm: input.breadth_norm,
        s_obj: input.s_obj,
        freshness: input.freshness,
        rumor_capped: input.rumor_capped,
        under_reported_boosted: input.under_reported_boosted,
        emergency_eligible: input.emergency_eligible,
        parent_group_count: input.parent_group_count,
        wire_collapsed_count: input.wire_collapsed_count,
        primary_region: input.primary_region.to_string(),
        sources: input.sources,
        framing_perspectives: input.framing_perspectives,
        published_at_unix: GENERATED_AT_UNIX - 5_400,
        updated_at_unix: GENERATED_AT_UNIX - 1_800,
    }
}

fn build_block(
    block_id: &str,
    label: &str,
    geo_mask: u64,
    specs: Vec<CardSpec>,
    sim_overrides: &[(usize, usize, u8)],
) -> ZoomBlockSnapshot {
    let n = specs.len();
    let mut hot_plane = HotPlaneSnapshot {
        story_ids: Vec::with_capacity(n),
        s_obj: Vec::with_capacity(n),
        freshness: Vec::with_capacity(n),
        geo_mask: Vec::with_capacity(n),
        topic_id: Vec::with_capacity(n),
        controversy_id: Vec::with_capacity(n),
        emergency_flag: Vec::with_capacity(n),
        primary_source_slot: vec![NO_SOURCE_SLOT; n],
        sim_u8: vec![0u8; n * n],
    };
    let mut cards = Vec::with_capacity(n);
    for spec in specs {
        hot_plane.story_ids.push(spec.card.story_id);
        hot_plane.s_obj.push(spec.card.s_obj);
        hot_plane.freshness.push(spec.card.freshness);
        hot_plane.geo_mask.push(spec.geo_mask);
        hot_plane.topic_id.push(spec.topic_id);
        hot_plane.controversy_id.push(spec.controversy_id);
        hot_plane.emergency_flag.push(spec.emergency_flag);
        cards.push(spec.card);
    }
    for i in 0..n {
        for j in 0..n {
            let sim = if i == j {
                255
            } else if hot_plane.topic_id[i] == hot_plane.topic_id[j] {
                96
            } else {
                24
            };
            hot_plane.sim_u8[i * n + j] = sim;
        }
    }
    for &(i, j, sim) in sim_overrides {
        hot_plane.sim_u8[i * n + j] = sim;
        hot_plane.sim_u8[j * n + i] = sim;
    }
    ZoomBlockSnapshot {
        block_id: block_id.to_string(),
        label: label.to_string(),
        geo_mask,
        hot_plane,
        cards,
    }
}

fn bengaluru_block() -> ZoomBlockSnapshot {
    let emergency = card(CardInput {
        story_id: 1001,
        headline_neutral:
            "BBMP opens 12 relief camps after overnight flooding in low-lying Bengaluru wards",
        summary_60w:
            "Heavy overnight rain flooded low-lying wards across Bengaluru, prompting the city municipal body to open 12 relief camps and deploy pumps. Control rooms are monitoring lake levels while fire and rescue teams evacuate residents from inundated streets. Official ward bulletins list road closures and temporary power cuts across affected zones.",
        tier: VerificationTier::Verified,
        evidence_gap: None,
        d_frame: 0.11,
        livelihood: 9.4,
        evidence: 8.8,
        breadth_norm: 7.2,
        s_obj: 8.56,
        freshness: 0.93,
        rumor_capped: false,
        under_reported_boosted: true,
        emergency_eligible: true,
        parent_group_count: 2,
        wire_collapsed_count: 1,
        primary_region: "Karnataka",
        sources: vec![
            source(
                "bbmp",
                "BBMP Ward Bulletin",
                "BBMP Official",
                "https://example.test/bbmp-flood-bulletin",
            ),
            source(
                "deccan-herald",
                "Deccan Herald",
                "Deccan Herald Group",
                "https://example.test/bengaluru-flood-relief",
            ),
        ],
        framing_perspectives: Vec::new(),
    });
    let metro = card(CardInput {
        story_id: 1002,
        headline_neutral:
            "Karnataka cabinet clears Bengaluru Metro Phase 3 funding and depot sites",
        summary_60w:
            "The Karnataka cabinet approved funding and two depot sites for Bengaluru Metro Phase 3, clearing the way for tenders covering new radial corridors. Transport officials said land acquisition notices will be issued for affected properties while a compensation timeline is prepared. Commuters await final route alignments and station locations before hearings begin.",
        tier: VerificationTier::Verified,
        evidence_gap: None,
        d_frame: 0.12,
        livelihood: 8.9,
        evidence: 8.9,
        breadth_norm: 8.9,
        s_obj: 8.90,
        freshness: 0.95,
        rumor_capped: false,
        under_reported_boosted: false,
        emergency_eligible: false,
        parent_group_count: 3,
        wire_collapsed_count: 2,
        primary_region: "Karnataka",
        sources: vec![
            source(
                "pib-karnataka",
                "PIB Karnataka",
                "PIB Official",
                "https://example.test/metro-phase-3-pib",
            ),
            source(
                "toi-bengaluru",
                "The Times of India Bengaluru",
                "Times Group",
                "https://example.test/metro-phase-3-toi",
            ),
        ],
        framing_perspectives: vec![
            perspective(
                "Deccan Herald",
                "Focuses on depot sites and land acquisition notices for affected wards.",
                "https://example.test/metro-phase-3-dh",
            ),
            perspective(
                "The Hindu",
                "Focuses on municipal funding share and tender timeline.",
                "https://example.test/metro-phase-3-hindu",
            ),
        ],
    });

    build_block(
        "IN-KA-BLR",
        "Bengaluru",
        GEO_BLR,
        vec![
            CardSpec {
                card: emergency,
                geo_mask: GEO_BLR,
                topic_id: 3,
                controversy_id: 0,
                emergency_flag: 1,
            },
            CardSpec {
                card: metro,
                geo_mask: GEO_BLR,
                topic_id: 2,
                controversy_id: 0,
                emergency_flag: 0,
            },
        ],
        &[],
    )
}

fn india_block() -> ZoomBlockSnapshot {
    let rbi = card(CardInput {
        story_id: 2001,
        headline_neutral:
            "RBI raises repo rate by 25 basis points and cites sticky food inflation",
        summary_60w:
            "The Reserve Bank of India raised the policy repo rate by 25 basis points, citing sticky food inflation and firm rural wage growth. The monetary policy committee kept its stance focused on bringing inflation toward the target while supporting credit flow. Borrowing costs for floating-rate retail and business loans will reset under existing contracts.",
        tier: VerificationTier::Verified,
        evidence_gap: None,
        d_frame: 0.42,
        livelihood: 8.2,
        evidence: 8.6,
        breadth_norm: 7.8,
        s_obj: 8.20,
        freshness: 0.86,
        rumor_capped: false,
        under_reported_boosted: false,
        emergency_eligible: false,
        parent_group_count: 3,
        wire_collapsed_count: 2,
        primary_region: "India",
        sources: vec![
            source(
                "rbi",
                "RBI Press Release",
                "RBI Official",
                "https://example.test/rbi-repo-statement",
            ),
            source(
                "businessline",
                "The Hindu BusinessLine",
                "The Hindu Group",
                "https://example.test/rbi-repo-businessline",
            ),
            source(
                "mint",
                "Mint",
                "HT Media",
                "https://example.test/rbi-repo-mint",
            ),
        ],
        framing_perspectives: vec![
            perspective(
                "The Hindu BusinessLine",
                "Emphasises inflation targeting, bond yields, and the committee vote split.",
                "https://example.test/rbi-framing-businessline",
            ),
            perspective(
                "Mint",
                "Emphasises home and auto loan EMI resets for households.",
                "https://example.test/rbi-framing-mint",
            ),
            perspective(
                "Business Standard",
                "Emphasises bank deposit rates and credit growth projections.",
                "https://example.test/rbi-framing-bs",
            ),
        ],
    });
    let waterways_primary = card(CardInput {
        story_id: 2002,
        headline_neutral:
            "Lok Sabha passes amendments expanding inland waterways regulatory board powers",
        summary_60w:
            "The Lok Sabha passed amendments expanding the inland waterways regulatory board's powers over dredging contracts and terminal fees. The bill sets safety audits for passenger vessels and creates a dispute window for state governments. Implementation rules will be notified after the upper house clears the measure and the president assents.",
        tier: VerificationTier::Verified,
        evidence_gap: None,
        d_frame: 0.18,
        livelihood: 7.6,
        evidence: 7.8,
        breadth_norm: 7.8,
        s_obj: 7.72,
        freshness: 0.80,
        rumor_capped: false,
        under_reported_boosted: false,
        emergency_eligible: false,
        parent_group_count: 2,
        wire_collapsed_count: 1,
        primary_region: "India",
        sources: vec![
            source(
                "sansad",
                "Lok Sabha Bulletin",
                "Parliament Official",
                "https://example.test/lok-sabha-waterways",
            ),
            source(
                "indian-express",
                "The Indian Express",
                "Indian Express Group",
                "https://example.test/waterways-ie",
            ),
        ],
        framing_perspectives: Vec::new(),
    });
    let waterways_duplicate = card(CardInput {
        story_id: 2003,
        headline_neutral:
            "Opposition walkout in Lok Sabha over inland waterways amendment bill",
        summary_60w:
            "Opposition benches staged a walkout while the Lok Sabha debated amendments expanding the inland waterways regulatory board's powers. Members sought a longer committee review of dredging contracts and terminal fee schedules. The presiding officer said written amendments would be accepted before the clause-by-clause vote concludes.",
        tier: VerificationTier::Developing,
        evidence_gap: None,
        d_frame: 0.16,
        livelihood: 7.2,
        evidence: 7.4,
        breadth_norm: 7.2,
        s_obj: 7.30,
        freshness: 0.78,
        rumor_capped: false,
        under_reported_boosted: false,
        emergency_eligible: false,
        parent_group_count: 2,
        wire_collapsed_count: 1,
        primary_region: "India",
        sources: vec![source(
            "pti",
            "Press Trust of India",
            "PTI Wire",
            "https://example.test/waterways-walkout",
        )],
        framing_perspectives: Vec::new(),
    });
    let rumor = card(CardInput {
        story_id: 2004,
        headline_neutral:
            "Unverified viral posts claim statewide power tariff waiver from next month",
        summary_60w:
            "Viral social media posts claim a statewide power tariff waiver starts next month, citing an unnamed utility official. No primary circular, tariff order, or second independent parent group corroborates the claim. Utilities have not issued a schedule, so readers should treat the waiver as an unverified claim pending an official order.",
        tier: VerificationTier::UnverifiedClaim,
        evidence_gap: Some(
            "No primary official circular or second independent parent group confirms the viral tariff waiver; treated as an unverified claim.",
        ),
        d_frame: 0.08,
        livelihood: 5.8,
        evidence: 3.1,
        breadth_norm: 6.8,
        s_obj: 4.50,
        freshness: 0.88,
        rumor_capped: true,
        under_reported_boosted: false,
        emergency_eligible: false,
        parent_group_count: 3,
        wire_collapsed_count: 4,
        primary_region: "India",
        sources: vec![
            source(
                "factcheck-soc",
                "Social Media Monitor",
                "Independent Monitor",
                "https://example.test/tariff-rumor-monitor",
            ),
            source(
                "wire-roundup",
                "Regional Wire Roundup",
                "Wire Syndicate",
                "https://example.test/tariff-rumor-roundup",
            ),
        ],
        framing_perspectives: Vec::new(),
    });
    let court = card(CardInput {
        story_id: 2005,
        headline_neutral:
            "Supreme Court directs states to publish pending court-appointed ombudsman reports",
        summary_60w:
            "The Supreme Court directed states to publish pending ombudsman reports on municipal service complaints within eight weeks. The order requires searchable public dashboards listing complaint closures and disciplinary actions. State governments may seek extensions with written reasons, while petitioners retain the right to inspect underlying case files.",
        tier: VerificationTier::Verified,
        evidence_gap: None,
        d_frame: 0.10,
        livelihood: 7.2,
        evidence: 7.6,
        breadth_norm: 6.5,
        s_obj: 7.11,
        freshness: 0.82,
        rumor_capped: false,
        under_reported_boosted: false,
        emergency_eligible: false,
        parent_group_count: 2,
        wire_collapsed_count: 0,
        primary_region: "India",
        sources: vec![
            source(
                "sci",
                "Supreme Court Registry",
                "Judiciary Official",
                "https://example.test/sc-ombudsman-order",
            ),
            source(
                "the-hindu",
                "The Hindu",
                "The Hindu Group",
                "https://example.test/sc-ombudsman-hindu",
            ),
        ],
        framing_perspectives: Vec::new(),
    });

    build_block(
        "IN",
        "India",
        GEO_IN,
        vec![
            CardSpec {
                card: rbi,
                geo_mask: GEO_IN,
                topic_id: 1,
                controversy_id: 0,
                emergency_flag: 0,
            },
            CardSpec {
                card: waterways_primary,
                geo_mask: GEO_IN,
                topic_id: 5,
                controversy_id: 7,
                emergency_flag: 0,
            },
            CardSpec {
                card: waterways_duplicate,
                geo_mask: GEO_IN,
                topic_id: 5,
                controversy_id: 7,
                emergency_flag: 0,
            },
            CardSpec {
                card: rumor,
                geo_mask: GEO_IN,
                topic_id: 4,
                controversy_id: 0,
                emergency_flag: 0,
            },
            CardSpec {
                card: court,
                geo_mask: GEO_IN,
                topic_id: 6,
                controversy_id: 0,
                emergency_flag: 0,
            },
        ],
        &[(1, 2, 240)],
    )
}

fn southeast_asia_block() -> ZoomBlockSnapshot {
    let payments = card(CardInput {
        story_id: 3001,
        headline_neutral:
            "ASEAN finance ministers sign cross-border QR payment linkage agreement",
        summary_60w:
            "ASEAN finance ministers signed an agreement linking national QR payment rails for cross-border retail transactions. The framework sets common settlement standards and merchant fee disclosure rules starting with pilot corridors. Central banks will publish participating institutions and dispute procedures before consumer rollout begins next year.",
        tier: VerificationTier::Verified,
        evidence_gap: None,
        d_frame: 0.31,
        livelihood: 7.6,
        evidence: 7.8,
        breadth_norm: 7.2,
        s_obj: 7.54,
        freshness: 0.84,
        rumor_capped: false,
        under_reported_boosted: false,
        emergency_eligible: false,
        parent_group_count: 3,
        wire_collapsed_count: 1,
        primary_region: "Southeast Asia",
        sources: vec![
            source(
                "asean-secretariat",
                "ASEAN Secretariat",
                "ASEAN Official",
                "https://example.test/asean-qr-agreement",
            ),
            source(
                "straits-times",
                "The Straits Times",
                "SPH Media",
                "https://example.test/asean-qr-straits",
            ),
            source(
                "jakarta-post",
                "The Jakarta Post",
                "Jakarta Post Media",
                "https://example.test/asean-qr-jakarta",
            ),
        ],
        framing_perspectives: vec![
            perspective(
                "The Straits Times",
                "Emphasises merchant fee transparency and regional settlement standards.",
                "https://example.test/asean-qr-framing-straits",
            ),
            perspective(
                "The Jakarta Post",
                "Emphasises small merchant onboarding and pilot corridor timelines.",
                "https://example.test/asean-qr-framing-jakarta",
            ),
        ],
    });
    let typhoon = card(CardInput {
        story_id: 3002,
        headline_neutral:
            "Vietnam province opens evacuation shelters as typhoon approaches central coast",
        summary_60w:
            "Authorities in central Vietnam opened evacuation shelters and suspended ferry routes as a typhoon approached the coast. Provincial disaster committees ordered fishing boats back to port and pre-positioned generators near clinics. Residents in low-lying districts were asked to move to designated schools before landfall tonight.",
        tier: VerificationTier::Verified,
        evidence_gap: None,
        d_frame: 0.14,
        livelihood: 7.6,
        evidence: 7.2,
        breadth_norm: 5.8,
        s_obj: 6.94,
        freshness: 0.90,
        rumor_capped: false,
        under_reported_boosted: false,
        emergency_eligible: false,
        parent_group_count: 2,
        wire_collapsed_count: 1,
        primary_region: "Vietnam",
        sources: vec![
            source(
                "vietnam-disaster",
                "Vietnam Disaster Agency",
                "Government Official",
                "https://example.test/vietnam-typhoon-order",
            ),
            source(
                "vnexpress",
                "VnExpress",
                "VnExpress Media",
                "https://example.test/vietnam-typhoon-vnexpress",
            ),
        ],
        framing_perspectives: Vec::new(),
    });

    build_block(
        "SEA",
        "Southeast Asia",
        GEO_SEA,
        vec![
            CardSpec {
                card: payments,
                geo_mask: GEO_SEA,
                topic_id: 1,
                controversy_id: 0,
                emergency_flag: 0,
            },
            CardSpec {
                card: typhoon,
                geo_mask: GEO_SEA,
                topic_id: 3,
                controversy_id: 0,
                emergency_flag: 0,
            },
        ],
        &[],
    )
}

pub fn build_demo_edition() -> EditionSnapshot {
    EditionSnapshot {
        schema_version: SNAPSHOT_SCHEMA_VERSION,
        edition_id: 1,
        generated_at_unix: GENERATED_AT_UNIX,
        blocks: vec![bengaluru_block(), india_block(), southeast_asia_block()],
    }
}
