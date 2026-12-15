//! Stage 02/03 sandboxed LLM synthesis with deterministic Rust verification gates.
//!
//! - Stage 02: ideology-blind rubric extraction over entity-masked text, then compiled
//!   deterministic scoring (`openscroll_core::scoring::score_cluster`).
//! - Stage 03: 2-gate breaking buffer, 2-pass Claim Matrix + 50–60 word synthesis,
//!   deterministic neutral-verb / word-budget / 100% numeric-fidelity lint with targeted
//!   repair loop, framing divergence (`D_frame`) gating, and Truth/Rumor `Evidence Gap`.

use std::collections::HashSet;
use std::fmt;

use openscroll_core::contracts::{
    CardSourceRef, ClaimTrackerStatus, EventCluster, FRAMING_DIVERGENCE_THRESHOLD,
    FramingPerspective, ScoredCluster, StoryCard,
};
use openscroll_core::geo::is_word_char;
use openscroll_core::lint::{
    AppliedReplacement, Neutralizer, check_word_budget, verify_numeric_fidelity,
};
use openscroll_core::masker::{EntityMasker, MaskSpan};
use openscroll_core::ranking::MAX_TOPICS;
use openscroll_core::registry::{
    OwnershipGraph, RegistryError, SourceEntry, SourceRegistry,
};
use openscroll_core::scoring::{
    ActionClass, ClusterScoreInput, OutletType, ScoringParams, VerificationTier, score_cluster,
};
use openscroll_core::vector::cosine_similarity;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::embed::{EmbedError, TextEmbedder};
use crate::llm::{LlmClient, LlmError, LlmMessage, LlmRequest};

/// Ideological labels that must never surface in outlet framing perspectives.
///
/// Ordered longest-first so longer variants are matched before any shorter prefix.
const BANNED_IDEOLOGICAL_LABELS: &[&str] = &[
    "conservative",
    "right-wing",
    "right wing",
    "far-right",
    "far right",
    "left-wing",
    "left wing",
    "rightist",
    "far-left",
    "far left",
    "leftist",
    "liberal",
];

const STAGE02_SYSTEM_PROMPT: &str = "You are a strictly ideology-blind rubric extractor for OpenScroll. Entities have been replaced by dynamic placeholders such as [PARTY_1], [OUTLET_A], [LEADER_1], and [CAMP_1]. Placeholders carry no fixed meaning. Score only concrete civic impact, scale, action class, and corroboration. Never guess hidden identities. Return only a valid JSON object.";

const CLAIM_MATRIX_SYSTEM_PROMPT: &str = "You are a strict grounded news claim-matrix extractor for OpenScroll. Extract only facts present in the source articles. Never invent numbers, quotes, or events. Never use ideological labels (left-wing, right-wing, far-left, far-right, liberal, conservative) when describing outlet framing perspectives. Return only a valid JSON object.";

const SYNTHESIS_SYSTEM_PROMPT: &str = "You are a strictly neutral news compressor for OpenScroll. Ground every claim and every number verbatim in the supplied sources. Never invent numbers. Never use loaded verbs, clickbait, or ideological labels. Return only a valid JSON object.";

/// Stage 02 rubric returned by the sandboxed LLM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlindRubricOutput {
    pub domain_score: f32,
    pub population_scale: f32,
    pub action_class: ActionClass,
    pub evidence_score: f32,
    pub gravity_half_life_hours: f32,
    pub gravity_exponent: f32,
}

/// Glass-box audit for one Stage 02 blind extraction call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlindRubricAudit {
    pub masked_prompt_preview: String,
    pub legend_count: usize,
    pub rubric: BlindRubricOutput,
}

/// Deterministic scoring context for [`score_event_cluster`].
pub struct Stage02Context<'a> {
    pub sources: &'a SourceRegistry,
    pub ownership: &'a OwnershipGraph,
    pub params: &'a ScoringParams,
    pub gate_config: &'a BreakingGateConfig,
    pub now_unix: i64,
}

/// Stage 03 2-gate breaking buffer configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakingGateConfig {
    pub min_hold_secs: i64,
    pub max_hold_secs: i64,
}

impl Default for BreakingGateConfig {
    fn default() -> Self {
        Self {
            min_hold_secs: 180,
            max_hold_secs: 600,
        }
    }
}

/// Outcome of the Stage 03 2-gate breaking buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BreakingGateDecision {
    PublishImmediately { reason: String },
    Hold { remaining_secs: i64 },
    ReleaseAfterHold,
}

/// Stage 03 Pass 1 claim matrix with neutral outlet framing perspectives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimMatrix {
    #[serde(default)]
    pub corroborated_facts: Vec<String>,
    #[serde(default)]
    pub unverified_claims: Vec<String>,
    #[serde(default)]
    pub official_counter_records: Vec<String>,
    #[serde(default)]
    pub evidence_gap: Option<String>,
    #[serde(default = "default_claim_tracker_status")]
    pub claim_tracker_status: ClaimTrackerStatus,
    #[serde(default)]
    pub outlet_framings: Vec<FramingPerspective>,
}

fn default_claim_tracker_status() -> ClaimTrackerStatus {
    ClaimTrackerStatus::Developing
}

/// Deterministic Stage 03 synthesis configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesisConfig {
    pub model: String,
    pub min_words: usize,
    pub max_words: usize,
    pub max_repair_attempts: usize,
    pub max_tokens: u32,
}

impl Default for SynthesisConfig {
    fn default() -> Self {
        Self {
            model: "gpt-4o-mini".to_string(),
            min_words: 50,
            max_words: 60,
            max_repair_attempts: 2,
            max_tokens: 1024,
        }
    }
}

/// Stage 03 glass-box audit emitted alongside every synthesized card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesisAudit {
    pub neutralizer_applied: Vec<AppliedReplacement>,
    pub repair_attempts: u8,
    pub d_frame: f32,
    pub claim_matrix: ClaimMatrix,
}

/// Manual error enum covering Stage 02/03 synthesis failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SynthesizeError {
    Llm(LlmError),
    ParseJson(String),
    Registry(RegistryError),
    WordBudgetExhausted {
        word_count: usize,
        min: usize,
        max: usize,
    },
    NumericFidelityExhausted {
        missing: Vec<String>,
    },
    Embed(EmbedError),
    EmptyCluster,
    MaskLeak {
        alias: String,
    },
}

impl fmt::Display for SynthesizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Llm(err) => write!(f, "LLM error: {err}"),
            Self::ParseJson(msg) => write!(f, "failed to parse LLM JSON: {msg}"),
            Self::Registry(err) => write!(f, "registry error: {err}"),
            Self::WordBudgetExhausted {
                word_count,
                min,
                max,
            } => write!(
                f,
                "summary word count {word_count} is outside required {min}-{max} words after repair attempts"
            ),
            Self::NumericFidelityExhausted { missing } => write!(
                f,
                "summary still contains ungrounded numeric tokens after repair attempts: {}",
                missing.join(", ")
            ),
            Self::Embed(err) => write!(f, "embedding error: {err}"),
            Self::EmptyCluster => f.write_str("event cluster contains no articles"),
            Self::MaskLeak { alias } => {
                write!(f, "masked prompt still contains raw entity alias '{alias}'")
            }
        }
    }
}

impl std::error::Error for SynthesizeError {}

impl From<LlmError> for SynthesizeError {
    fn from(err: LlmError) -> Self {
        Self::Llm(err)
    }
}

impl From<RegistryError> for SynthesizeError {
    fn from(err: RegistryError) -> Self {
        Self::Registry(err)
    }
}

impl From<EmbedError> for SynthesizeError {
    fn from(err: EmbedError) -> Self {
        Self::Embed(err)
    }
}

/// Context bundle for Stage 03 synthesis.
pub struct SynthesisContext<'a> {
    pub sources: &'a SourceRegistry,
    pub llm: &'a dyn LlmClient,
    pub embedder: &'a dyn TextEmbedder,
    pub neutralizer: &'a Neutralizer,
    pub config: &'a SynthesisConfig,
    pub now_unix: i64,
}

/// Stage 02: masks all cluster article titles and bodies, verifies zero raw aliases leaked
/// into the prompt, calls the sandboxed LLM for a blind rubric, and clamps numeric outputs.
pub async fn extract_blind_rubric(
    cluster: &EventCluster,
    masker: &EntityMasker,
    llm: &dyn LlmClient,
    config: &SynthesisConfig,
) -> Result<BlindRubricAudit, SynthesizeError> {
    if cluster.articles.is_empty() {
        return Err(SynthesizeError::EmptyCluster);
    }

    let mut raw_texts: Vec<&str> = Vec::with_capacity(cluster.articles.len() * 2);
    for article in &cluster.articles {
        raw_texts.push(article.title.as_str());
        raw_texts.push(article.body_text.as_str());
    }
    let batch = masker.mask_batch(&raw_texts);

    let mut masked_articles = String::new();
    for (index, pair) in batch.items.chunks(2).enumerate() {
        let title = &pair[0].masked_text;
        let body = pair.get(1).map_or("", |item| item.masked_text.as_str());
        masked_articles.push_str(&format!(
            "[Article {}]\nTitle: {}\nBody: {}\n\n",
            index + 1,
            title,
            body
        ));
    }

    let user_prompt = format!(
        "Extract an ideology-blind rubric from the masked articles below.\nReturn ONLY a JSON object with this exact schema:\n{{\n  \"domain_score\": <number 0..10>,\n  \"population_scale\": <number 0..10>,\n  \"action_class\": \"Enacted\" | \"FormalProposal\" | \"TalkOrReaction\",\n  \"evidence_score\": <number 0..10>,\n  \"gravity_half_life_hours\": <number>,\n  \"gravity_exponent\": <number>\n}}\nScoring guidance:\n- domain_score: impact on safety, cost of living, rights, health, and jobs (0-10).\n- population_scale: number of people affected (0-10).\n- action_class: Enacted for laws, verdicts, rate changes, outages, disasters, layoffs; FormalProposal for bills, draft rules, formal probes; TalkOrReaction for speeches, insults, viral disputes, uncorroborated statements.\n- evidence_score: corroboration across independent sources and primary records (0-10).\n- gravity_half_life_hours: factual novelty half-life in hours.\n- gravity_exponent: decay exponent.\n\nMasked articles:\n{masked_articles}"
    );

    let mut spans: Vec<MaskSpan> = Vec::new();
    for item in &batch.items {
        spans.extend(item.spans.iter().cloned());
    }
    if let Some(alias) = find_raw_alias_leak(&user_prompt, &spans) {
        return Err(SynthesizeError::MaskLeak { alias });
    }

    let request = LlmRequest {
        model: config.model.clone(),
        messages: vec![
            LlmMessage::system(STAGE02_SYSTEM_PROMPT),
            LlmMessage::user(user_prompt.clone()),
        ],
        temperature: 0.0,
        max_tokens: config.max_tokens,
        json_mode: true,
    };
    let response = llm.complete(&request).await?;
    let rubric: BlindRubricOutput =
        parse_json(&response.content, "stage 02 blind rubric")?;
    let rubric = clamp_rubric(rubric);

    Ok(BlindRubricAudit {
        masked_prompt_preview: prefix_chars(&user_prompt, 1024),
        legend_count: batch.legend.len(),
        rubric,
    })
}

/// Stage 02: runs blind rubric extraction then hands off to compiled deterministic scoring.
pub async fn score_event_cluster(
    cluster: &EventCluster,
    masker: &EntityMasker,
    llm: &dyn LlmClient,
    config: &SynthesisConfig,
    context: &Stage02Context<'_>,
) -> Result<(ScoredCluster, BlindRubricAudit), SynthesizeError> {
    let audit = extract_blind_rubric(cluster, masker, llm, config).await?;
    let rubric = &audit.rubric;

    let source_ids: Vec<&str> = cluster
        .articles
        .iter()
        .map(|article| article.source_id.as_str())
        .collect();
    let collapsed = context
        .ownership
        .collapse_sources(&source_ids, context.sources)?;
    let region_vetted_count = context
        .ownership
        .region_vetted_count(&cluster.geo_scope.primary_region);
    let hours_since_material_update =
        now_unix_minus(cluster.last_material_update_at, context.now_unix) as f32 / 3600.0;

    let input = ClusterScoreInput {
        domain_score: rubric.domain_score,
        population_scale: rubric.population_scale,
        action_class: rubric.action_class,
        evidence_score: rubric.evidence_score,
        parent_group_types: collapsed.outlet_types.clone(),
        camp_correlation_rho: collapsed.camp_correlation_rho,
        region_vetted_count,
        hours_since_material_update,
        gravity_half_life_hours: rubric.gravity_half_life_hours,
        gravity_exponent: rubric.gravity_exponent,
    };
    let score = score_cluster(&input, context.params);
    let breaking_hold = matches!(
        evaluate_breaking_gate_with_coverage(
            cluster,
            &collapsed.parent_groups,
            &collapsed.outlet_types,
            score.verification_tier,
            context.now_unix,
            context.gate_config,
        ),
        BreakingGateDecision::Hold { .. }
    );
    let scored =
        ScoredCluster::from_objective(cluster.cluster_id, score, breaking_hold);
    Ok((scored, audit))
}

/// Stage 03 Part B: deterministic 2-gate breaking buffer.
///
/// Publishes immediately when two or more distinct parent groups corroborate the story or
/// when an official primary source is present. Otherwise holds single-outlet reports for
/// `min_hold_secs` (or `max_hold_secs` for unverified claims) from first-seen publication.
pub fn evaluate_breaking_gate(
    cluster: &EventCluster,
    verification_tier: VerificationTier,
    now_unix: i64,
    config: &BreakingGateConfig,
) -> BreakingGateDecision {
    evaluate_breaking_gate_with_coverage(
        cluster,
        &cluster.parent_groups,
        &cluster.outlet_types,
        verification_tier,
        now_unix,
        config,
    )
}

/// Evaluates the 2-gate breaking buffer against an explicit deduplicated ownership coverage
/// (for example, freshly collapsed [`CollapsedCoverage`](openscroll_core::registry::CollapsedCoverage)
/// parent groups and outlet types).
fn evaluate_breaking_gate_with_coverage(
    cluster: &EventCluster,
    parent_groups: &[String],
    outlet_types: &[OutletType],
    verification_tier: VerificationTier,
    now_unix: i64,
    config: &BreakingGateConfig,
) -> BreakingGateDecision {
    let distinct_groups: HashSet<&str> = parent_groups
        .iter()
        .map(|group| group.trim())
        .filter(|group| !group.is_empty())
        .collect();
    if distinct_groups.len() >= 2 {
        return BreakingGateDecision::PublishImmediately {
            reason: "multiple independent parent groups corroborate the event".to_string(),
        };
    }
    if outlet_types.contains(&OutletType::OfficialPrimary) {
        return BreakingGateDecision::PublishImmediately {
            reason: "official primary source record present".to_string(),
        };
    }

    let first_seen_unix = cluster
        .articles
        .iter()
        .map(|article| article.published_at)
        .min()
        .unwrap_or(cluster.last_material_update_at);
    let base_hold = config.min_hold_secs.max(0);
    let max_hold = config.max_hold_secs.max(base_hold);
    let required_hold = if verification_tier == VerificationTier::UnverifiedClaim {
        max_hold
    } else {
        base_hold
    };
    let age = now_unix.saturating_sub(first_seen_unix);
    if age >= required_hold {
        BreakingGateDecision::ReleaseAfterHold
    } else {
        BreakingGateDecision::Hold {
            remaining_secs: required_hold - age,
        }
    }
}

/// Stage 03 Part C: framing divergence `max_{i<j, g_i != g_j} (1 - cosine(v_i, v_j))`.
///
/// Returns `0.0` when fewer than two distinct parent groups are represented.
pub fn compute_framing_divergence(
    framings: &[FramingPerspective],
    embedder: &dyn TextEmbedder,
) -> Result<f32, SynthesizeError> {
    let distinct_groups: HashSet<&str> = framings
        .iter()
        .map(|framing| framing.parent_group.as_str())
        .collect();
    if distinct_groups.len() < 2 {
        return Ok(0.0);
    }

    let texts: Vec<&str> = framings
        .iter()
        .map(|framing| framing.focus_summary.as_str())
        .collect();
    let vectors = embedder.embed_batch(&texts)?;
    if vectors.len() != framings.len() {
        return Err(SynthesizeError::Embed(EmbedError::ModelOutput(format!(
            "embedder returned {} vectors for {} framing perspectives",
            vectors.len(),
            framings.len()
        ))));
    }

    let mut max_divergence = 0.0_f32;
    for (i, (framing_i, vector_i)) in framings.iter().zip(vectors.iter()).enumerate() {
        for (framing_j, vector_j) in framings
            .iter()
            .zip(vectors.iter())
            .skip(i.saturating_add(1))
        {
            if framing_i.parent_group == framing_j.parent_group {
                continue;
            }
            let similarity = cosine_similarity(vector_i, vector_j);
            let divergence = (1.0 - similarity).clamp(0.0, 2.0);
            if divergence > max_divergence {
                max_divergence = divergence;
            }
        }
    }
    Ok(max_divergence)
}

/// Stage 03 Part C: 2-pass Claim Matrix synthesis with deterministic verification repair loop.
pub async fn synthesize_story_card(
    cluster: &EventCluster,
    scored: &ScoredCluster,
    context: &SynthesisContext<'_>,
) -> Result<(StoryCard, SynthesisAudit), SynthesizeError> {
    if cluster.articles.is_empty() {
        return Err(SynthesizeError::EmptyCluster);
    }

    let mut source_sections = String::new();
    let mut source_texts: Vec<&str> = Vec::with_capacity(cluster.articles.len() * 2);
    let mut card_sources: Vec<CardSourceRef> = Vec::new();
    let mut seen_sources: HashSet<String> = HashSet::new();
    for (index, article) in cluster.articles.iter().enumerate() {
        let entry: &SourceEntry = context.sources.get(&article.source_id).ok_or_else(|| {
            RegistryError::UnknownSource(article.source_id.clone())
        })?;
        source_texts.push(article.title.as_str());
        source_texts.push(article.body_text.as_str());
        source_sections.push_str(&format!(
            "[Article {}]\nOutlet: {}\nParent group: {}\nURL: {}\nTitle: {}\nBody: {}\n\n",
            index + 1,
            entry.name,
            entry.parent_group,
            article.url,
            article.title,
            article.body_text
        ));
        if seen_sources.insert(entry.id.clone()) {
            card_sources.push(CardSourceRef {
                source_id: entry.id.clone(),
                source_name: entry.name.clone(),
                parent_group: entry.parent_group.clone(),
                outlet_type: entry.outlet_type,
                url: article.url.clone(),
            });
        }
    }

    let pass1_prompt = build_claim_matrix_prompt(&source_sections);
    let pass1_content = call_json_llm(
        context.llm,
        context.config,
        CLAIM_MATRIX_SYSTEM_PROMPT,
        &pass1_prompt,
    )
    .await?;
    let mut claim_matrix: ClaimMatrix =
        parse_json(&pass1_content, "stage 03 claim matrix")?;
    claim_matrix.outlet_framings =
        sanitize_framing_perspectives(&claim_matrix.outlet_framings);
    claim_matrix.evidence_gap = claim_matrix
        .evidence_gap
        .and_then(|gap| {
            let trimmed = gap.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
    if scored.score.verification_tier == VerificationTier::UnverifiedClaim
        && claim_matrix.evidence_gap.is_none()
    {
        claim_matrix.evidence_gap = Some(format!(
            "Evidence Gap: claims remain unverified (evidence score {:.1}/10) without sufficient independent corroboration.",
            scored.score.evidence
        ));
    }

    let claim_matrix_json = serde_json::to_string(&claim_matrix)
        .map_err(|err| SynthesizeError::ParseJson(format!("claim matrix serialization: {err}")))?;
    let pass2_prompt = build_story_card_prompt(
        &claim_matrix_json,
        &source_sections,
        context.config.min_words,
        context.config.max_words,
    );
    let pass2_content = call_json_llm(
        context.llm,
        context.config,
        SYNTHESIS_SYSTEM_PROMPT,
        &pass2_prompt,
    )
    .await?;
    let draft: StoryCardDraft = parse_json(&pass2_content, "stage 03 story card")?;
    let mut current = neutralize_and_verify(
        draft,
        context.neutralizer,
        &source_texts,
        context.config,
    );
    let mut repair_attempts: u8 = 0;

    while current.word_result.is_err() || current.numeric_result.is_err() {
        if usize::from(repair_attempts) >= context.config.max_repair_attempts {
            return Err(verification_exhausted_error(&current, context.config));
        }
        let repair_prompt = build_repair_prompt(
            &current,
            &claim_matrix_json,
            &source_sections,
            context.config,
        );
        repair_attempts = repair_attempts.saturating_add(1);
        let repair_content = call_json_llm(
            context.llm,
            context.config,
            SYNTHESIS_SYSTEM_PROMPT,
            &repair_prompt,
        )
        .await?;
        let repaired_draft: StoryCardDraft =
            parse_json(&repair_content, "stage 03 repair synthesis")?;
        current = neutralize_and_verify(
            repaired_draft,
            context.neutralizer,
            &source_texts,
            context.config,
        );
    }

    let word_count = match current.word_result {
        Ok(count) | Err(count) => count,
    };
    let framed = claim_matrix.outlet_framings.clone();
    let d_frame = compute_framing_divergence(&framed, context.embedder)?;
    let framing_perspectives = if d_frame >= FRAMING_DIVERGENCE_THRESHOLD {
        framed
    } else {
        Vec::new()
    };

    let published_at = cluster
        .articles
        .iter()
        .map(|article| article.published_at)
        .min()
        .unwrap_or(cluster.last_material_update_at);
    let updated_at = context
        .now_unix
        .max(cluster.last_material_update_at)
        .max(published_at);
    let headline_neutral = current.headline;
    let summary_60w = current.summary;
    let neutralizer_applied = current.applied;
    let topic_id = (cluster.cluster_id % (MAX_TOPICS as u64)) as u8;
    let controversy_id: u16 = 0;

    let card = StoryCard {
        story_id: cluster.cluster_id,
        cluster_id: cluster.cluster_id,
        headline_neutral,
        summary_60w,
        word_count: word_count.min(usize::from(u16::MAX)) as u16,
        badge: scored.score.verification_tier,
        evidence_gap: claim_matrix.evidence_gap.clone(),
        d_frame,
        framing_perspectives,
        claim_tracker_status: claim_matrix.claim_tracker_status,
        primary_region: cluster.geo_scope.primary_region.clone(),
        geo_mask: cluster.geo_scope.geo_mask,
        topic_id,
        controversy_id,
        score: scored.score,
        sources: card_sources,
        published_at,
        updated_at,
    };
    let audit = SynthesisAudit {
        neutralizer_applied,
        repair_attempts,
        d_frame,
        claim_matrix,
    };
    Ok((card, audit))
}

#[derive(Debug, Clone, Deserialize)]
struct StoryCardDraft {
    headline_neutral: String,
    summary_60w: String,
}

struct NeutralizedDraft {
    headline: String,
    summary: String,
    applied: Vec<AppliedReplacement>,
    word_result: Result<usize, usize>,
    numeric_result: Result<(), Vec<String>>,
}

fn neutralize_and_verify(
    draft: StoryCardDraft,
    neutralizer: &Neutralizer,
    source_texts: &[&str],
    config: &SynthesisConfig,
) -> NeutralizedDraft {
    let headline_result = neutralizer.neutralize(draft.headline_neutral.trim());
    let summary_result = neutralizer.neutralize(draft.summary_60w.trim());
    let mut applied = Vec::with_capacity(
        headline_result.applied.len() + summary_result.applied.len(),
    );
    applied.extend(headline_result.applied);
    applied.extend(summary_result.applied);
    let word_result = check_word_budget(
        &summary_result.text,
        config.min_words,
        config.max_words,
    );
    let numeric_result = verify_draft_numeric_fidelity(
        &headline_result.text,
        &summary_result.text,
        source_texts,
    );
    NeutralizedDraft {
        headline: headline_result.text,
        summary: summary_result.text,
        applied,
        word_result,
        numeric_result,
    }
}

/// Verifies 100% verbatim numeric fidelity on both the headline and the 60-word summary,
/// merging ungrounded tokens in deterministic encounter order without duplicates.
fn verify_draft_numeric_fidelity(
    headline: &str,
    summary: &str,
    source_texts: &[&str],
) -> Result<(), Vec<String>> {
    let mut missing = Vec::new();
    let mut seen = HashSet::new();
    for text in [headline, summary] {
        if let Err(tokens) = verify_numeric_fidelity(text, source_texts) {
            for token in tokens {
                if seen.insert(token.clone()) {
                    missing.push(token);
                }
            }
        }
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}

fn verification_exhausted_error(
    draft: &NeutralizedDraft,
    config: &SynthesisConfig,
) -> SynthesizeError {
    if let Err(missing) = &draft.numeric_result {
        return SynthesizeError::NumericFidelityExhausted {
            missing: missing.clone(),
        };
    }
    let word_count = match draft.word_result {
        Ok(count) | Err(count) => count,
    };
    SynthesizeError::WordBudgetExhausted {
        word_count,
        min: config.min_words,
        max: config.max_words,
    }
}

async fn call_json_llm(
    llm: &dyn LlmClient,
    config: &SynthesisConfig,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, SynthesizeError> {
    let request = LlmRequest {
        model: config.model.clone(),
        messages: vec![
            LlmMessage::system(system_prompt),
            LlmMessage::user(user_prompt),
        ],
        temperature: 0.0,
        max_tokens: config.max_tokens,
        json_mode: true,
    };
    let response = llm.complete(&request).await?;
    Ok(response.content)
}

fn build_claim_matrix_prompt(source_sections: &str) -> String {
    format!(
        "Extract a neutral claim matrix from the source articles below.\nReturn ONLY a JSON object with this exact schema:\n{{\n  \"corroborated_facts\": [\"...\"],\n  \"unverified_claims\": [\"...\"],\n  \"official_counter_records\": [\"...\"],\n  \"evidence_gap\": \"...\" or null,\n  \"claim_tracker_status\": \"Corroborated\" | \"Developing\" | \"Disputed\" | \"Unverified\" | \"OfficialRecordOnly\",\n  \"outlet_framings\": [\n    {{\"outlet_name\": \"...\", \"parent_group\": \"...\", \"focus_summary\": \"neutral factual emphasis only\", \"source_url\": \"...\"}}\n  ]\n}}\nRules:\n- corroborated_facts are confirmed by at least two independent parent groups or an official primary record.\n- unverified_claims are single-source or uncorroborated assertions.\n- official_counter_records are primary official denials, clarifications, or records only if present in the sources.\n- Never use left-wing, right-wing, far-left, far-right, liberal, or conservative labels in focus_summary.\n\nSource articles:\n{source_sections}"
    )
}

fn build_story_card_prompt(
    claim_matrix_json: &str,
    source_sections: &str,
    min_words: usize,
    max_words: usize,
) -> String {
    format!(
        "Write a neutral story card from the claim matrix and source articles below.\nReturn ONLY a JSON object with this exact schema:\n{{\"headline_neutral\": \"...\", \"summary_60w\": \"...\"}}\nConstraints:\n- summary_60w must contain between {min_words} and {max_words} words inclusive.\n- Every numeric token in summary_60w must appear verbatim in the source articles.\n- Use plain neutral verbs only; no loaded verbs or clickbait.\n- Do not use ideological labels.\n\nClaim matrix JSON:\n{claim_matrix_json}\n\nSource articles:\n{source_sections}"
    )
}

fn build_repair_prompt(
    current: &NeutralizedDraft,
    claim_matrix_json: &str,
    source_sections: &str,
    config: &SynthesisConfig,
) -> String {
    let word_count = match current.word_result {
        Ok(count) | Err(count) => count,
    };
    let missing_text = match &current.numeric_result {
        Ok(()) => "none".to_string(),
        Err(missing) => missing.join(", "),
    };
    format!(
        "The previous draft failed deterministic verification.\nWord count: {word_count} (required {min}-{max} words inclusive).\nUngrounded numeric tokens: {missing_text}.\nPrevious headline: {headline}\nPrevious summary: {summary}\nClaim matrix JSON: {claim_matrix_json}\nSource articles:\n{source_sections}\nRewrite the story card now. Return ONLY a JSON object with keys \"headline_neutral\" and \"summary_60w\". BOTH headline_neutral and summary_60w must use ONLY numbers verbatim from the source articles. The summary must be {min}-{max} words, must use neutral verbs, and must avoid all ideological labels.",
        min = config.min_words,
        max = config.max_words,
        headline = current.headline,
        summary = current.summary,
    )
}

fn parse_json<T: DeserializeOwned>(
    content: &str,
    stage: &str,
) -> Result<T, SynthesizeError> {
    serde_json::from_str::<T>(content.trim())
        .map_err(|err| SynthesizeError::ParseJson(format!("{stage}: {err}")))
}

fn clamp_score(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 10.0)
    } else {
        0.0
    }
}

fn clamp_rubric(mut rubric: BlindRubricOutput) -> BlindRubricOutput {
    rubric.domain_score = clamp_score(rubric.domain_score);
    rubric.population_scale = clamp_score(rubric.population_scale);
    rubric.evidence_score = clamp_score(rubric.evidence_score);
    rubric.gravity_half_life_hours = if rubric.gravity_half_life_hours.is_finite() {
        rubric.gravity_half_life_hours.clamp(0.5, 168.0)
    } else {
        8.0
    };
    rubric.gravity_exponent = if rubric.gravity_exponent.is_finite() {
        rubric.gravity_exponent.clamp(0.0, 10.0)
    } else {
        1.0
    };
    rubric
}

fn find_raw_alias_leak(prompt: &str, spans: &[MaskSpan]) -> Option<String> {
    let folded_prompt = prompt.to_ascii_lowercase();
    for span in spans {
        let alias = span.matched.trim();
        if alias.is_empty() {
            continue;
        }
        let folded_alias = alias.to_ascii_lowercase();
        let mut search_from = 0usize;
        while search_from < folded_prompt.len() {
            let Some(offset) = folded_prompt[search_from..].find(&folded_alias) else {
                break;
            };
            let start = search_from + offset;
            let end = start + folded_alias.len();
            let prev_ok = prompt[..start]
                .chars()
                .next_back()
                .is_none_or(|ch| !is_word_char(ch));
            let next_ok = prompt
                .get(end..)
                .is_none_or(|rest| rest.chars().next().is_none_or(|ch| !is_word_char(ch)));
            if prev_ok && next_ok {
                return Some(span.matched.clone());
            }
            let advance = folded_prompt[start..]
                .chars()
                .next()
                .map_or(1, char::len_utf8);
            search_from = start.saturating_add(advance);
        }
    }
    None
}

fn sanitize_framing_perspectives(framings: &[FramingPerspective]) -> Vec<FramingPerspective> {
    framings
        .iter()
        .filter_map(|framing| {
            let cleaned = strip_banned_ideological_labels(&framing.focus_summary);
            if cleaned.is_empty() {
                return None;
            }
            Some(FramingPerspective {
                outlet_name: framing.outlet_name.clone(),
                parent_group: framing.parent_group.clone(),
                focus_summary: cleaned,
                source_url: framing.source_url.clone(),
            })
        })
        .collect()
}

/// Removes banned ideological camp labels on word boundaries (ASCII case-insensitive)
/// and collapses resulting whitespace runs deterministically.
fn strip_banned_ideological_labels(text: &str) -> String {
    let folded = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    while pos < text.len() {
        let prev_ok = text[..pos]
            .chars()
            .next_back()
            .is_none_or(|ch| !is_word_char(ch));
        let mut matched_len = None;
        if prev_ok {
            for &label in BANNED_IDEOLOGICAL_LABELS {
                if folded[pos..].starts_with(label) {
                    let end = pos + label.len();
                    if text.is_char_boundary(end) {
                        let next_ok = text[end..]
                            .chars()
                            .next()
                            .is_none_or(|ch| !is_word_char(ch));
                        if next_ok {
                            matched_len = Some(label.len());
                            break;
                        }
                    }
                }
            }
        }
        if let Some(len) = matched_len {
            out.push(' ');
            pos += len;
            continue;
        }
        let Some(ch) = text[pos..].chars().next() else {
            break;
        };
        out.push(ch);
        pos += ch.len_utf8();
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn prefix_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    text.chars().take(max_chars).collect()
}

fn now_unix_minus(then_unix: i64, now_unix: i64) -> i64 {
    now_unix.saturating_sub(then_unix).max(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Mutex;

    use openscroll_core::contracts::{GeoScope, RawArticle, ScoreFlag};
    use openscroll_core::scoring::ObjectiveScore;
    use serde_json::{Value, json};

    use crate::embed::HashProjectionEmbedder;
    use crate::llm::LlmResponse;

    const SOURCES_YAML: &str = include_str!("../../../registries/sources.yaml");
    const OWNERSHIP_JSON: &str = include_str!("../../../registries/ownership_graph.json");
    const MASK_JSON: &str = include_str!("../../../registries/entity_mask_dict.json");
    const NEUTRAL_VERBS_JSON: &str = include_str!("../../../registries/neutral_verbs.json");

    const GROUNDED_SUMMARY: &str = "The Reserve Bank of India cut the repo rate by 25 basis points to 6.00 percent on Monday, a decision that lowers home loan interest costs for borrowers across the country while banks adjust deposit rates and lending terms for customers nationwide today, and financial planners review household budgets and savings plans carefully after the announcement.";

    const HALLUCINATED_SUMMARY: &str = "The Reserve Bank of India cut the repo rate by 45 basis points to 6.00 percent on Monday, a decision that lowers home loan interest costs for borrowers across the country while banks adjust deposit rates and lending terms for customers nationwide today, and financial planners review household budgets and savings plans carefully after the announcement.";

    const SLAMMED_SUMMARY: &str = "The Reserve Bank of India cut the repo rate by 25 basis points to 6.00 percent on Monday, a move slammed by some economists, which lowers home loan interest costs for borrowers across the country while banks adjust deposit rates and lending terms for customers nationwide and financial planners review household budgets and savings plans carefully after the announcement.";

    struct MockLlm {
        responses: Mutex<VecDeque<Result<LlmResponse, LlmError>>>,
        requests: Mutex<Vec<LlmRequest>>,
    }

    impl MockLlm {
        fn from_values(values: Vec<Value>) -> Self {
            let responses = values
                .into_iter()
                .map(|value| {
                    Ok(LlmResponse {
                        content: value.to_string(),
                        model: "mock-model".to_string(),
                        usage: None,
                    })
                })
                .collect();
            Self {
                responses: Mutex::new(responses),
                requests: Mutex::new(Vec::new()),
            }
        }

        fn requests(&self) -> Vec<LlmRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl LlmClient for MockLlm {
        fn complete<'a>(
            &'a self,
            request: &'a LlmRequest,
        ) -> Pin<Box<dyn Future<Output = Result<LlmResponse, LlmError>> + Send + 'a>>
        {
            self.requests.lock().unwrap().push(request.clone());
            let response = self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .expect("mock LLM response queue exhausted");
            Box::pin(async move { response })
        }
    }

    fn sources() -> SourceRegistry {
        SourceRegistry::from_yaml_str(SOURCES_YAML).expect("sources")
    }

    fn ownership() -> OwnershipGraph {
        OwnershipGraph::from_json_str(OWNERSHIP_JSON).expect("ownership")
    }

    fn masker() -> EntityMasker {
        EntityMasker::from_json_str(MASK_JSON).expect("masker")
    }

    fn neutralizer() -> Neutralizer {
        Neutralizer::from_json_str(NEUTRAL_VERBS_JSON).expect("neutralizer")
    }

    fn raw_article(source_id: &str, url: &str, published_at: i64, title: &str, body: &str) -> RawArticle {
        RawArticle {
            article_id: RawArticle::compute_id(source_id, url),
            source_id: source_id.to_string(),
            url: url.to_string(),
            lang: "en".to_string(),
            published_at,
            title: title.to_string(),
            body_text: body.to_string(),
            citations: Vec::new(),
        }
    }

    fn make_cluster(
        articles: Vec<RawArticle>,
        parent_groups: Vec<String>,
        outlet_types: Vec<OutletType>,
        region: &str,
        last_material_update_at: i64,
    ) -> EventCluster {
        EventCluster {
            cluster_id: 42,
            articles,
            wire_collapsed_count: 0,
            parent_groups,
            outlet_types,
            geo_scope: GeoScope {
                primary_region: region.to_string(),
                region_ids: vec![region.to_string()],
                geo_mask: 1,
            },
            entities: Vec::new(),
            centroid_vec: vec![0.25, -0.5],
            last_material_update_at,
        }
    }

    fn rubric_json(
        domain_score: f32,
        population_scale: f32,
        action_class: &str,
        evidence_score: f32,
    ) -> Value {
        json!({
            "domain_score": domain_score,
            "population_scale": population_scale,
            "action_class": action_class,
            "evidence_score": evidence_score,
            "gravity_half_life_hours": 8.0,
            "gravity_exponent": 1.5
        })
    }

    fn claim_matrix_value(framings: Vec<Value>) -> Value {
        json!({
            "corroborated_facts": ["The RBI cut the repo rate by 25 basis points to 6.00 percent."],
            "unverified_claims": [],
            "official_counter_records": [],
            "evidence_gap": null,
            "claim_tracker_status": "Corroborated",
            "outlet_framings": framings
        })
    }

    fn framing_value(outlet: &str, parent_group: &str, focus_summary: &str, url: &str) -> Value {
        json!({
            "outlet_name": outlet,
            "parent_group": parent_group,
            "focus_summary": focus_summary,
            "source_url": url
        })
    }

    fn draft_value(headline: &str, summary: &str) -> Value {
        json!({
            "headline_neutral": headline,
            "summary_60w": summary
        })
    }

    fn stage03_cluster() -> EventCluster {
        let body = "The Reserve Bank of India cut the repo rate by 25 basis points to 6.00 percent on Monday, lowering home loan costs for borrowers across the country.";
        let hindu = raw_article(
            "the_hindu_national",
            "https://example.com/rbi",
            1_800_000_000,
            "RBI cuts repo rate by 25 bps to 6.00 percent",
            body,
        );
        let express = raw_article(
            "indian_express_india",
            "https://example.com/rbi-ie",
            1_800_000_120,
            "RBI cuts repo rate by 25 bps to 6.00 percent",
            body,
        );
        make_cluster(
            vec![hindu, express],
            vec!["grp_hindu".to_string(), "grp_indian_express".to_string()],
            vec![OutletType::NationalDaily, OutletType::NationalDaily],
            "IN",
            1_800_000_600,
        )
    }

    fn scored_with_tier(cluster_id: u64, tier: VerificationTier) -> ScoredCluster {
        let evidence = if tier == VerificationTier::UnverifiedClaim {
            2.0
        } else {
            7.0
        };
        let score = ObjectiveScore {
            s_obj: 6.0,
            livelihood: 7.0,
            evidence,
            breadth_norm: 5.0,
            freshness: 0.9,
            verification_tier: tier,
            rumor_capped: tier == VerificationTier::UnverifiedClaim,
            under_reported_boosted: false,
            emergency_eligible: false,
        };
        ScoredCluster::from_objective(cluster_id, score, false)
    }

    fn combined_prompt(request: &LlmRequest) -> String {
        request
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[tokio::test]
    async fn stage02_masks_entities_and_enforces_rumor_ceiling() {
        let cluster = make_cluster(
            vec![
                raw_article(
                    "the_hindu_national",
                    "https://example.com/a",
                    1_800_000_000,
                    "BJP and Congress clash over The Hindu report",
                    "Congress and BJP traded barbs while NDTV and The Hindu carried the story.",
                ),
                raw_article(
                    "indian_express_india",
                    "https://example.com/b",
                    1_800_000_100,
                    "Congress responds to BJP attack",
                    "The Indian Express reported that BJP and Congress accused each other.",
                ),
            ],
            vec![
                "grp_hindu".to_string(),
                "grp_indian_express".to_string(),
            ],
            vec![OutletType::NationalDaily, OutletType::NationalDaily],
            "IN",
            1_800_000_300,
        );
        let masker = masker();
        let llm = MockLlm::from_values(vec![rubric_json(8.0, 8.0, "Enacted", 2.0)]);
        let config = SynthesisConfig::default();
        let sources = sources();
        let ownership = ownership();
        let params = ScoringParams::default();
        let gate_config = BreakingGateConfig::default();
        let context = Stage02Context {
            sources: &sources,
            ownership: &ownership,
            params: &params,
            gate_config: &gate_config,
            now_unix: 1_800_000_400,
        };

        let (scored, audit) =
            score_event_cluster(&cluster, &masker, &llm, &config, &context)
                .await
                .expect("stage 02 scoring succeeds");

        let requests = llm.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].temperature, 0.0);
        assert!(requests[0].json_mode);
        let prompt = combined_prompt(&requests[0]);
        assert!(prompt.contains("[PARTY_1]"), "prompt={prompt}");
        assert!(prompt.contains("[OUTLET_A]"), "prompt={prompt}");
        assert!(!prompt.contains("BJP"), "prompt leaked BJP");
        assert!(!prompt.contains("Congress"), "prompt leaked Congress");
        assert!(!prompt.contains("The Hindu"), "prompt leaked The Hindu");
        assert!(!prompt.contains("NDTV"), "prompt leaked NDTV");
        assert!(!prompt.contains("Indian Express"), "prompt leaked Indian Express");
        assert!(audit.legend_count >= 3);
        assert!(audit.masked_prompt_preview.contains("[PARTY_1]"));
        assert!(!audit.masked_prompt_preview.contains("BJP"));

        assert!(scored.score.rumor_capped);
        assert!(scored.score.s_obj <= 4.5);
        assert_eq!(
            scored.score.verification_tier,
            VerificationTier::UnverifiedClaim
        );
        assert!(scored.flags.contains(&ScoreFlag::RumorCapped));
        assert_eq!(scored.cluster_id, 42);
        assert_eq!(audit.rubric.domain_score, 8.0);
    }

    #[tokio::test]
    async fn stage02_assam_local_scoop_triggers_escape_hatch_and_clamps_scores() {
        let cluster = make_cluster(
            vec![
                raw_article(
                    "assam_tribune",
                    "https://example.com/assam-a",
                    1_800_000_000,
                    "Brahmaputra floodwaters inundate Guwahati relief wards",
                    "District disaster teams deployed rescue boats across Guwahati and low-lying Assam districts.",
                ),
                raw_article(
                    "rbi_press",
                    "https://example.com/assam-b",
                    1_800_000_060,
                    "Official flood relief advisory for Assam",
                    "Primary official advisory confirms rescue operations across Guwahati relief wards in Assam.",
                ),
            ],
            vec!["grp_assam_tribune".to_string(), "official_rbi".to_string()],
            vec![OutletType::RegionalLocal, OutletType::OfficialPrimary],
            "IN-AS",
            1_800_000_100,
        );
        let masker = masker();
        let mut rubric = rubric_json(9.5, 8.8, "Enacted", 8.8);
        rubric["domain_score"] = json!(99.0);
        let llm = MockLlm::from_values(vec![rubric]);
        let config = SynthesisConfig::default();
        let sources = sources();
        let ownership = ownership();
        let params = ScoringParams::default();
        let gate_config = BreakingGateConfig::default();
        let context = Stage02Context {
            sources: &sources,
            ownership: &ownership,
            params: &params,
            gate_config: &gate_config,
            now_unix: 1_800_000_200,
        };

        let (scored, audit) =
            score_event_cluster(&cluster, &masker, &llm, &config, &context)
                .await
                .expect("stage 02 scoring succeeds");

        assert_eq!(audit.rubric.domain_score, 10.0);
        assert!(scored.score.under_reported_boosted);
        assert!(scored.score.breadth_norm >= 6.5);
        assert!(scored.score.s_obj > 8.0);
        assert!(!scored.flags.contains(&ScoreFlag::BreakingHold));
    }

    #[tokio::test]
    async fn stage02_empty_cluster_returns_empty_error_without_calling_llm() {
        let cluster = make_cluster(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            "IN",
            1_800_000_000,
        );
        let llm = MockLlm::from_values(Vec::new());
        let config = SynthesisConfig::default();
        let err = extract_blind_rubric(&cluster, &masker(), &llm, &config)
            .await
            .unwrap_err();
        assert_eq!(err, SynthesizeError::EmptyCluster);
        assert!(llm.requests().is_empty());
    }

    #[test]
    fn breaking_gate_defaults_and_two_gate_rules() {
        let config = BreakingGateConfig::default();
        assert_eq!(config.min_hold_secs, 180);
        assert_eq!(config.max_hold_secs, 600);

        let single_outlet_cluster = make_cluster(
            vec![raw_article(
                "assam_tribune",
                "https://example.com/one",
                1_000,
                "Single outlet report",
                "Body",
            )],
            vec!["grp_assam_tribune".to_string()],
            vec![OutletType::RegionalLocal],
            "IN-AS",
            1_000,
        );
        assert_eq!(
            evaluate_breaking_gate(
                &single_outlet_cluster,
                VerificationTier::Developing,
                1_060,
                &config
            ),
            BreakingGateDecision::Hold { remaining_secs: 120 }
        );
        assert_eq!(
            evaluate_breaking_gate(
                &single_outlet_cluster,
                VerificationTier::Developing,
                1_180,
                &config
            ),
            BreakingGateDecision::ReleaseAfterHold
        );
        assert_eq!(
            evaluate_breaking_gate(
                &single_outlet_cluster,
                VerificationTier::UnverifiedClaim,
                1_300,
                &config
            ),
            BreakingGateDecision::Hold { remaining_secs: 300 }
        );
        assert_eq!(
            evaluate_breaking_gate(
                &single_outlet_cluster,
                VerificationTier::UnverifiedClaim,
                1_600,
                &config
            ),
            BreakingGateDecision::ReleaseAfterHold
        );

        let two_groups_cluster = make_cluster(
            vec![raw_article(
                "the_hindu_national",
                "https://example.com/two",
                1_000,
                "Two groups",
                "Body",
            )],
            vec!["grp_hindu".to_string(), "grp_indian_express".to_string()],
            vec![OutletType::NationalDaily],
            "IN",
            1_000,
        );
        assert!(matches!(
            evaluate_breaking_gate(
                &two_groups_cluster,
                VerificationTier::Verified,
                1_000,
                &config
            ),
            BreakingGateDecision::PublishImmediately { .. }
        ));

        let official_cluster = make_cluster(
            vec![raw_article(
                "rbi_press",
                "https://example.com/primary",
                1_000,
                "Primary document",
                "Body",
            )],
            vec!["official_rbi".to_string()],
            vec![OutletType::OfficialPrimary],
            "IN",
            1_000,
        );
        assert!(matches!(
            evaluate_breaking_gate(
                &official_cluster,
                VerificationTier::Developing,
                1_000,
                &config
            ),
            BreakingGateDecision::PublishImmediately { .. }
        ));
    }

    #[test]
    fn breaking_gate_holds_duplicate_sister_parent_groups() {
        let cluster = make_cluster(
            vec![
                raw_article(
                    "the_hindu_national",
                    "https://example.com/sister-a",
                    1_000,
                    "Sister outlet report",
                    "Body",
                ),
                raw_article(
                    "the_hindu_blr",
                    "https://example.com/sister-b",
                    1_030,
                    "Sister outlet report",
                    "Body",
                ),
            ],
            vec!["grp_hindu".to_string(), "grp_hindu".to_string()],
            vec![OutletType::NationalDaily, OutletType::NationalDaily],
            "IN",
            1_030,
        );
        assert_eq!(
            evaluate_breaking_gate(
                &cluster,
                VerificationTier::Developing,
                1_060,
                &BreakingGateConfig::default()
            ),
            BreakingGateDecision::Hold { remaining_secs: 120 }
        );
    }

    #[tokio::test]
    async fn stage02_score_event_cluster_uses_collapsed_sister_coverage_for_breaking_hold() {
        let cluster = make_cluster(
            vec![
                raw_article(
                    "the_hindu_national",
                    "https://example.com/sister-a",
                    1_800_000_000,
                    "Sister outlet report",
                    "Body",
                ),
                raw_article(
                    "the_hindu_blr",
                    "https://example.com/sister-b",
                    1_800_000_010,
                    "Sister outlet report",
                    "Body",
                ),
            ],
            vec!["grp_hindu".to_string(), "grp_hindu".to_string()],
            vec![OutletType::NationalDaily, OutletType::NationalDaily],
            "IN",
            1_800_000_010,
        );
        let masker = masker();
        let llm = MockLlm::from_values(vec![rubric_json(8.0, 8.0, "Enacted", 8.0)]);
        let config = SynthesisConfig::default();
        let sources = sources();
        let ownership = ownership();
        let params = ScoringParams::default();
        let gate_config = BreakingGateConfig::default();
        let context = Stage02Context {
            sources: &sources,
            ownership: &ownership,
            params: &params,
            gate_config: &gate_config,
            now_unix: 1_800_000_060,
        };

        let (scored, _audit) =
            score_event_cluster(&cluster, &masker, &llm, &config, &context)
                .await
                .expect("stage 02 scoring succeeds");
        assert!(scored.flags.contains(&ScoreFlag::BreakingHold));
    }

    #[tokio::test]
    async fn stage03_hallucinated_headline_number_triggers_repair_and_exhausts() {
        let cluster = stage03_cluster();
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::Verified);
        let llm = MockLlm::from_values(vec![
            claim_matrix_value(Vec::new()),
            draft_value("RBI cuts repo rate by 45 bps", GROUNDED_SUMMARY),
            draft_value("RBI cuts repo rate by 45 bps", GROUNDED_SUMMARY),
            draft_value("RBI cuts repo rate by 45 bps", GROUNDED_SUMMARY),
        ]);
        let config = SynthesisConfig::default();
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };

        let err = synthesize_story_card(&cluster, &scored, &context)
            .await
            .unwrap_err();
        match err {
            SynthesizeError::NumericFidelityExhausted { missing } => {
                assert_eq!(missing, vec!["45".to_string()]);
            }
            other => panic!("expected NumericFidelityExhausted, got {other}"),
        }
        let requests = llm.requests();
        assert_eq!(requests.len(), 4);
        let repair_prompt = combined_prompt(&requests[2]);
        assert!(repair_prompt.contains("Ungrounded numeric tokens: 45"));
        assert!(repair_prompt.contains(
            "BOTH headline_neutral and summary_60w must use ONLY numbers verbatim from the source articles."
        ));
    }

    #[tokio::test]
    async fn stage03_topic_id_respects_max_topics_and_defaults_controversy_zero() {
        let mut cluster = stage03_cluster();
        cluster.cluster_id = 130;
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::Verified);
        let llm = MockLlm::from_values(vec![
            claim_matrix_value(Vec::new()),
            draft_value("RBI cuts repo rate by 25 bps", GROUNDED_SUMMARY),
        ]);
        let config = SynthesisConfig::default();
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };

        let (card, _audit) = synthesize_story_card(&cluster, &scored, &context)
            .await
            .expect("synthesis succeeds");
        assert_eq!(card.topic_id, (130_u64 % MAX_TOPICS as u64) as u8);
        assert!((card.topic_id as usize) < MAX_TOPICS);
        assert_eq!(card.controversy_id, 0);
    }

    #[tokio::test]
    async fn stage03_repairs_hallucinated_number_then_passes_lint() {
        let cluster = stage03_cluster();
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::Verified);
        let llm = MockLlm::from_values(vec![
            claim_matrix_value(Vec::new()),
            draft_value("RBI cuts repo rate by 25 bps", HALLUCINATED_SUMMARY),
            draft_value("RBI cuts repo rate by 25 bps", GROUNDED_SUMMARY),
        ]);
        let config = SynthesisConfig::default();
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };

        let (card, audit) = synthesize_story_card(&cluster, &scored, &context)
            .await
            .expect("repair should succeed");
        assert_eq!(card.summary_60w, GROUNDED_SUMMARY);
        assert_eq!(audit.repair_attempts, 1);
        assert!(check_word_budget(&card.summary_60w, 50, 60).is_ok());
        let source_texts: Vec<&str> = cluster
            .articles
            .iter()
            .flat_map(|article| [article.title.as_str(), article.body_text.as_str()])
            .collect();
        assert!(
            verify_numeric_fidelity(&card.summary_60w, &source_texts).is_ok()
        );
        assert!(audit.neutralizer_applied.is_empty());
        assert_eq!(card.word_count as usize, 56);
        assert_eq!(card.sources.len(), 2);
        assert_eq!(card.published_at, 1_800_000_000);
        assert_eq!(card.updated_at, 1_800_001_000);

        let requests = llm.requests();
        assert_eq!(requests.len(), 3);
        let repair_prompt = combined_prompt(&requests[2]);
        assert!(
            repair_prompt.contains("Ungrounded numeric tokens: 45"),
            "repair prompt missing token: {repair_prompt}"
        );
        assert!(repair_prompt.contains("required 50-60 words"));
        for request in &requests {
            assert_eq!(request.temperature, 0.0);
            assert!(request.json_mode);
        }
    }

    #[tokio::test]
    async fn stage03_persistent_hallucinated_number_exhausts_repairs() {
        let cluster = stage03_cluster();
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::Verified);
        let llm = MockLlm::from_values(vec![
            claim_matrix_value(Vec::new()),
            draft_value("RBI cuts repo rate by 45 bps", HALLUCINATED_SUMMARY),
            draft_value("RBI cuts repo rate by 45 bps", HALLUCINATED_SUMMARY),
            draft_value("RBI cuts repo rate by 45 bps", HALLUCINATED_SUMMARY),
        ]);
        let config = SynthesisConfig::default();
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };

        let err = synthesize_story_card(&cluster, &scored, &context)
            .await
            .unwrap_err();
        match err {
            SynthesizeError::NumericFidelityExhausted { missing } => {
                assert_eq!(missing, vec!["45".to_string()]);
            }
            other => panic!("expected NumericFidelityExhausted, got {other}"),
        }
        assert_eq!(llm.requests().len(), 4);
    }

    #[tokio::test]
    async fn stage03_word_budget_exhaustion_returns_typed_error() {
        let cluster = stage03_cluster();
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::Verified);
        let llm = MockLlm::from_values(vec![
            claim_matrix_value(Vec::new()),
            draft_value(
                "RBI cuts repo rate",
                "RBI cut rates by 25 basis points to 6.00 percent.",
            ),
        ]);
        let config = SynthesisConfig {
            max_repair_attempts: 0,
            ..SynthesisConfig::default()
        };
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };

        let err = synthesize_story_card(&cluster, &scored, &context)
            .await
            .unwrap_err();
        assert_eq!(
            err,
            SynthesizeError::WordBudgetExhausted {
                word_count: 10,
                min: 50,
                max: 60,
            }
        );
    }

    #[tokio::test]
    async fn stage03_neutralizes_loaded_verbs_and_records_audit_trace() {
        let cluster = stage03_cluster();
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::Verified);
        let llm = MockLlm::from_values(vec![
            claim_matrix_value(Vec::new()),
            draft_value(
                "BIG SHOCK: Minister slammed over fee",
                SLAMMED_SUMMARY,
            ),
        ]);
        let config = SynthesisConfig::default();
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };

        let (card, audit) = synthesize_story_card(&cluster, &scored, &context)
            .await
            .expect("neutralization should still pass lint");
        assert_eq!(card.headline_neutral, "Update: Minister criticized over fee");
        assert!(card.summary_60w.contains("criticized"));
        assert!(!card.summary_60w.to_ascii_lowercase().contains("slammed"));
        assert_eq!(card.word_count, 59);
        assert!(
            audit
                .neutralizer_applied
                .iter()
                .any(|item| item.matched == "BIG SHOCK" && item.replacement == "Update")
        );
        assert!(
            audit
                .neutralizer_applied
                .iter()
                .any(|item| item.matched == "slammed" && item.replacement == "criticized")
        );
    }

    #[tokio::test]
    async fn stage03_divergent_framings_populate_perspectives_and_strip_labels() {
        let cluster = stage03_cluster();
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::Verified);
        let framings = vec![
            framing_value(
                "The Hindu",
                "grp_hindu",
                "left-wing critics focus on Guwahati flood relief camps, displaced Assam families, drinking water and medical supplies",
                "https://example.com/a",
            ),
            framing_value(
                "Indian Express",
                "grp_indian_express",
                "RBI monetary policy repo rate inflation bond yields and bank deposit lending margins",
                "https://example.com/b",
            ),
        ];
        let llm = MockLlm::from_values(vec![
            claim_matrix_value(framings),
            draft_value("RBI cuts repo rate by 25 bps", GROUNDED_SUMMARY),
        ]);
        let config = SynthesisConfig::default();
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };

        let (card, audit) = synthesize_story_card(&cluster, &scored, &context)
            .await
            .expect("synthesis succeeds");
        assert!(
            card.d_frame >= FRAMING_DIVERGENCE_THRESHOLD,
            "d_frame={}",
            card.d_frame
        );
        assert_eq!(card.d_frame, audit.d_frame);
        assert_eq!(card.framing_perspectives.len(), 2);
        assert!(card.should_show_framing());
        for perspective in &card.framing_perspectives {
            assert!(
                !perspective
                    .focus_summary
                    .to_ascii_lowercase()
                    .contains("left-wing")
            );
        }
        assert!(
            audit
                .claim_matrix
                .outlet_framings
                .iter()
                .all(|perspective| !perspective
                    .focus_summary
                    .to_ascii_lowercase()
                    .contains("left-wing"))
        );
    }

    #[tokio::test]
    async fn stage03_near_identical_framings_clear_perspectives() {
        let cluster = stage03_cluster();
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::Verified);
        let same_focus = "RBI cuts repo rate by 25 basis points to 6.00 percent";
        let framings = vec![
            framing_value(
                "The Hindu",
                "grp_hindu",
                same_focus,
                "https://example.com/a",
            ),
            framing_value(
                "Indian Express",
                "grp_indian_express",
                same_focus,
                "https://example.com/b",
            ),
        ];
        let llm = MockLlm::from_values(vec![
            claim_matrix_value(framings),
            draft_value("RBI cuts repo rate by 25 bps", GROUNDED_SUMMARY),
        ]);
        let config = SynthesisConfig::default();
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };

        let (card, audit) = synthesize_story_card(&cluster, &scored, &context)
            .await
            .expect("synthesis succeeds");
        assert!(
            card.d_frame < FRAMING_DIVERGENCE_THRESHOLD,
            "d_frame={}",
            card.d_frame
        );
        assert!(card.framing_perspectives.is_empty());
        assert!(!card.should_show_framing());
        assert_eq!(audit.d_frame, card.d_frame);
    }

    #[tokio::test]
    async fn stage03_unverified_claim_always_emits_evidence_gap() {
        let cluster = stage03_cluster();
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::UnverifiedClaim);
        let llm = MockLlm::from_values(vec![
            claim_matrix_value(Vec::new()),
            draft_value("RBI cuts repo rate by 25 bps", GROUNDED_SUMMARY),
        ]);
        let config = SynthesisConfig::default();
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };

        let (card, audit) = synthesize_story_card(&cluster, &scored, &context)
            .await
            .expect("synthesis succeeds");
        assert_eq!(card.badge, VerificationTier::UnverifiedClaim);
        let gap = card.evidence_gap.as_deref().expect("evidence gap present");
        assert!(gap.contains("Evidence Gap"));
        assert_eq!(audit.claim_matrix.evidence_gap.as_deref(), Some(gap));
    }

    struct FailingEmbedder;

    impl TextEmbedder for FailingEmbedder {
        fn dim(&self) -> usize {
            4
        }

        fn embed_batch(&self, _texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
            Err(EmbedError::ModelOutput("embedding failure".to_string()))
        }
    }

    #[test]
    fn framing_divergence_requires_two_parent_groups_and_propagates_embed_errors() {
        let same_group = vec![
            framing_value("The Hindu", "grp_hindu", "flood relief camps in Assam", "https://a"),
            framing_value("The Hindu BLR", "grp_hindu", "monetary policy repo rate inflation", "https://b"),
        ];
        let same_group_framings: Vec<FramingPerspective> = same_group
            .into_iter()
            .map(|value| serde_json::from_value(value).expect("framing"))
            .collect();
        assert_eq!(
            compute_framing_divergence(&same_group_framings, &FailingEmbedder)
                .expect("short-circuits before embedding"),
            0.0
        );

        let distinct_groups = vec![
            framing_value("The Hindu", "grp_hindu", "flood relief camps in Assam", "https://a"),
            framing_value("Indian Express", "grp_indian_express", "monetary policy repo rate inflation", "https://b"),
        ];
        let distinct_framings: Vec<FramingPerspective> = distinct_groups
            .into_iter()
            .map(|value| serde_json::from_value(value).expect("framing"))
            .collect();
        assert!(matches!(
            compute_framing_divergence(&distinct_framings, &FailingEmbedder),
            Err(SynthesizeError::Embed(EmbedError::ModelOutput(_)))
        ));
    }

    #[tokio::test]
    async fn stage03_empty_cluster_returns_empty_error() {
        let cluster = make_cluster(Vec::new(), Vec::new(), Vec::new(), "IN", 1_800_000_000);
        let scored = scored_with_tier(cluster.cluster_id, VerificationTier::Developing);
        let llm = MockLlm::from_values(Vec::new());
        let config = SynthesisConfig::default();
        let neutralizer = neutralizer();
        let embedder = HashProjectionEmbedder::default();
        let sources = sources();
        let context = SynthesisContext {
            sources: &sources,
            llm: &llm,
            embedder: &embedder,
            neutralizer: &neutralizer,
            config: &config,
            now_unix: 1_800_001_000,
        };
        let err = synthesize_story_card(&cluster, &scored, &context)
            .await
            .unwrap_err();
        assert_eq!(err, SynthesizeError::EmptyCluster);
    }

    #[test]
    fn sanitizer_removes_all_banned_labels_on_word_boundaries() {
        assert_eq!(
            strip_banned_ideological_labels(
                "A LEFT-WING, far-right liberal conservative right-wing and far-left take on left-wingish ideas"
            ),
            "A , and take on left-wingish ideas"
        );
        assert_eq!(
            strip_banned_ideological_labels(
                "far left FAR RIGHT Left Wing right wing leftist rightist framing"
            ),
            "framing"
        );
        assert_eq!(
            strip_banned_ideological_labels("Neutral factual framing only"),
            "Neutral factual framing only"
        );
    }

    #[test]
    fn masked_prompt_leak_detector_respects_word_boundaries() {
        let spans = vec![MaskSpan {
            matched: "AP".to_string(),
            canonical_id: "ap".to_string(),
            category: openscroll_core::masker::EntityCategory::Outlet,
            placeholder: "[OUTLET_A]".to_string(),
            byte_start: 0,
            byte_end: 2,
        }];
        assert!(find_raw_alias_leak("mapping the API endpoints", &spans).is_none());
        assert_eq!(
            find_raw_alias_leak("reported by AP today", &spans),
            Some("AP".to_string())
        );
    }
}
