//! Stage 02 blind entity masker backed by a `daachorse` double-array Aho-Corasick automaton.
//!
//! Placeholders are deliberately assigned in first-appearance order per category within each
//! `mask` or `mask_batch` call — never statically bound to an entity ID. This keeps the masked
//! text ideology-blind while preserving coreference: every alias of the same canonical entity
//! maps to the same placeholder.

use std::collections::BTreeMap;
use std::fmt;

use daachorse::{CharwiseDoubleArrayAhoCorasick, CharwiseDoubleArrayAhoCorasickBuilder, MatchKind};
use serde::{Deserialize, Serialize};

use crate::geo::{fold_ascii_lowercase, is_word_char, next_char_boundary};

/// Category of a registered entity, which determines its dynamic placeholder prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EntityCategory {
    Party,
    Outlet,
    Leader,
    Camp,
}

impl EntityCategory {
    #[inline]
    fn slot(self) -> usize {
        match self {
            Self::Party => 0,
            Self::Outlet => 1,
            Self::Leader => 2,
            Self::Camp => 3,
        }
    }
}

/// One entry in the public `registries/entity_mask_dict.json` registry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityRule {
    pub canonical_id: String,
    pub category: EntityCategory,
    pub aliases: Vec<String>,
}

/// Errors returned while constructing an [`EntityMasker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaskerError {
    /// The registry JSON was malformed, missing required fields, or had an invalid category.
    InvalidJson(String),
    /// The registry declares `version: 0`, which is not supported.
    UnsupportedVersion(u32),
    /// An entity rule had an empty or whitespace-only canonical_id.
    EmptyCanonicalId,
    /// Two entity rules declared the same canonical_id.
    DuplicateCanonicalId(String),
    /// An entity rule had no aliases, or one of its aliases was empty/whitespace-only.
    EmptyAlias { canonical_id: String },
    /// The same normalized alias was mapped to two different canonical entities.
    ConflictingAlias {
        alias: String,
        first: String,
        second: String,
    },
    /// The underlying double-array Aho-Corasick automaton rejected the alias set.
    Automaton(String),
}

impl fmt::Display for MaskerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(message) => write!(f, "invalid entity-mask registry JSON: {message}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported entity-mask registry version: {version}")
            }
            Self::EmptyCanonicalId => f.write_str("entity canonical_id must not be empty"),
            Self::DuplicateCanonicalId(canonical_id) => {
                write!(f, "duplicate entity canonical_id '{canonical_id}'")
            }
            Self::EmptyAlias { canonical_id } => {
                write!(f, "entity '{canonical_id}' must have non-empty aliases")
            }
            Self::ConflictingAlias {
                alias,
                first,
                second,
            } => write!(
                f,
                "entity alias '{alias}' conflicts between '{first}' and '{second}'"
            ),
            Self::Automaton(message) => {
                write!(f, "failed to build entity-mask automaton: {message}")
            }
        }
    }
}

impl std::error::Error for MaskerError {}

/// One masked alias occurrence recorded against exact UTF-8 byte offsets in the original text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskSpan {
    /// Exact original slice `input[byte_start..byte_end]`.
    pub matched: String,
    pub canonical_id: String,
    pub category: EntityCategory,
    pub placeholder: String,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// One dynamic placeholder-to-entity binding in the per-call legend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaceholderBinding {
    pub placeholder: String,
    pub canonical_id: String,
    pub category: EntityCategory,
}

/// Result of masking a single text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskResult {
    pub masked_text: String,
    pub spans: Vec<MaskSpan>,
    /// Bindings in placeholder-assignment (first-appearance) order.
    pub legend: Vec<PlaceholderBinding>,
}

/// One masked article item inside a [`BatchMaskResult`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskedText {
    pub masked_text: String,
    pub spans: Vec<MaskSpan>,
}

/// Result of masking a cluster of texts with one shared dynamic legend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchMaskResult {
    pub items: Vec<MaskedText>,
    /// Shared bindings in placeholder-assignment (first-appearance) order across all items.
    pub legend: Vec<PlaceholderBinding>,
}

#[derive(Debug, Deserialize)]
struct MaskerRegistryJson {
    version: u32,
    entities: Vec<EntityRule>,
}

#[derive(Debug, Clone)]
struct Entity {
    canonical_id: String,
    category: EntityCategory,
}

#[derive(Debug, Clone)]
struct MaskRule {
    /// ASCII-lowercased alias used for case-insensitive matching.
    pattern: String,
    entity_idx: usize,
    /// Number of Unicode scalar values in `pattern` (longest-match priority key).
    char_len: usize,
    /// Index of the longest other rule whose `pattern` is a strict prefix of this one.
    shorter_prefix: Option<usize>,
}

#[derive(Debug)]
struct LegendState {
    placeholders: Vec<Option<String>>,
    next_index: [usize; 4],
    legend: Vec<PlaceholderBinding>,
}

impl LegendState {
    fn new(entity_count: usize) -> Self {
        Self {
            placeholders: vec![None; entity_count],
            next_index: [0; 4],
            legend: Vec::new(),
        }
    }

    fn placeholder_for(&mut self, entities: &[Entity], entity_idx: usize) -> &str {
        if self.placeholders[entity_idx].is_none() {
            let entity = &entities[entity_idx];
            let slot = entity.category.slot();
            self.next_index[slot] += 1;
            let ordinal = self.next_index[slot];
            let placeholder = format_placeholder(entity.category, ordinal);
            self.legend.push(PlaceholderBinding {
                placeholder: placeholder.clone(),
                canonical_id: entity.canonical_id.clone(),
                category: entity.category,
            });
            self.placeholders[entity_idx] = Some(placeholder);
        }
        self.placeholders[entity_idx]
            .as_deref()
            .expect("placeholder was assigned above")
    }
}

fn format_placeholder(category: EntityCategory, ordinal: usize) -> String {
    match category {
        EntityCategory::Party => format!("[PARTY_{ordinal}]"),
        EntityCategory::Outlet => format!("[OUTLET_{}]", outlet_label(ordinal)),
        EntityCategory::Leader => format!("[LEADER_{ordinal}]"),
        EntityCategory::Camp => format!("[CAMP_{ordinal}]"),
    }
}

/// Bijective base-26 uppercase label: 1 -> A, 26 -> Z, 27 -> AA, 28 -> AB, ...
fn outlet_label(mut ordinal: usize) -> String {
    debug_assert!(ordinal >= 1);
    let mut letters: Vec<u8> = Vec::new();
    while ordinal > 0 {
        ordinal -= 1;
        letters.push(b'A' + (ordinal % 26) as u8);
        ordinal /= 26;
    }
    letters.iter().rev().map(|&byte| char::from(byte)).collect()
}

/// Deterministic Stage 02 blind entity masker backed by a double-array Aho-Corasick automaton.
#[derive(Clone)]
pub struct EntityMasker {
    automaton: CharwiseDoubleArrayAhoCorasick<usize>,
    /// Mask rules sorted by descending char length, then lexicographically.
    rules: Vec<MaskRule>,
    entities: Vec<Entity>,
}

impl fmt::Debug for EntityMasker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EntityMasker")
            .field("entities", &self.entities.len())
            .field("aliases", &self.rules.len())
            .finish_non_exhaustive()
    }
}

impl EntityMasker {
    /// Parses the public `registries/entity_mask_dict.json` payload and builds a masker.
    pub fn from_json_str(json: &str) -> Result<Self, MaskerError> {
        let registry: MaskerRegistryJson =
            serde_json::from_str(json).map_err(|err| MaskerError::InvalidJson(err.to_string()))?;
        if registry.version == 0 {
            return Err(MaskerError::UnsupportedVersion(0));
        }

        let mut entities: Vec<Entity> = Vec::with_capacity(registry.entities.len());
        let mut entity_index: BTreeMap<String, usize> = BTreeMap::new();
        let mut alias_owner: BTreeMap<String, String> = BTreeMap::new();
        let mut raw_rules: Vec<(String, usize)> = Vec::new();

        for rule in registry.entities {
            if rule.canonical_id.trim().is_empty() {
                return Err(MaskerError::EmptyCanonicalId);
            }
            if entity_index.contains_key(&rule.canonical_id) {
                return Err(MaskerError::DuplicateCanonicalId(rule.canonical_id));
            }
            if rule.aliases.is_empty() || rule.aliases.iter().any(|alias| alias.trim().is_empty()) {
                return Err(MaskerError::EmptyAlias {
                    canonical_id: rule.canonical_id,
                });
            }

            let idx = entities.len();
            entity_index.insert(rule.canonical_id.clone(), idx);
            entities.push(Entity {
                canonical_id: rule.canonical_id.clone(),
                category: rule.category,
            });

            for alias in rule.aliases {
                let folded = fold_ascii_lowercase(&alias).into_owned();
                if let Some(existing) = alias_owner.get(&folded) {
                    if existing != &rule.canonical_id {
                        return Err(MaskerError::ConflictingAlias {
                            alias: folded,
                            first: existing.clone(),
                            second: rule.canonical_id,
                        });
                    }
                    continue;
                }
                alias_owner.insert(folded.clone(), rule.canonical_id.clone());
                raw_rules.push((folded, idx));
            }
        }

        let mut rules: Vec<MaskRule> = raw_rules
            .into_iter()
            .map(|(pattern, entity_idx)| MaskRule {
                char_len: pattern.chars().count(),
                pattern,
                entity_idx,
                shorter_prefix: None,
            })
            .collect();
        rules.sort_by(|a, b| {
            b.char_len
                .cmp(&a.char_len)
                .then_with(|| a.pattern.cmp(&b.pattern))
        });

        // Precompute the strict-prefix fallback chain once at construction. Because rules are
        // sorted by descending length, any strict prefix appears later in `rules`.
        for i in 0..rules.len() {
            let pattern = rules[i].pattern.clone();
            let mut best: Option<usize> = None;
            for (j, other) in rules.iter().enumerate().skip(i + 1) {
                if other.pattern.len() >= pattern.len() {
                    continue;
                }
                if pattern.starts_with(&other.pattern)
                    && best.is_none_or(|b| other.pattern.len() > rules[b].pattern.len())
                {
                    best = Some(j);
                }
            }
            rules[i].shorter_prefix = best;
        }

        // Build the automaton in `rules` order so `found.value()` indexes `self.rules` directly.
        let automaton: CharwiseDoubleArrayAhoCorasick<usize> =
            CharwiseDoubleArrayAhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .use_prefilter(false)
                .build(rules.iter().map(|rule| rule.pattern.as_str()))
                .map_err(|err| MaskerError::Automaton(err.to_string()))?;

        Ok(Self {
            automaton,
            rules,
            entities,
        })
    }

    /// Returns the number of canonical entities loaded.
    #[inline]
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    /// Returns `true` when no canonical entities are loaded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Masks all boundary-valid entity aliases in `text` with dynamically assigned placeholders
    /// in first-appearance order per category.
    pub fn mask(&self, text: &str) -> MaskResult {
        let mut legend = LegendState::new(self.entities.len());
        let (masked_text, spans) = self.mask_with_legend(text, &mut legend);
        MaskResult {
            masked_text,
            spans,
            legend: legend.legend,
        }
    }

    /// Masks a cluster of texts while maintaining one shared dynamic legend across every item,
    /// so a given entity keeps the same placeholder in every article of the cluster.
    pub fn mask_batch(&self, texts: &[&str]) -> BatchMaskResult {
        let mut legend = LegendState::new(self.entities.len());
        let mut items = Vec::with_capacity(texts.len());
        for text in texts {
            let (masked_text, spans) = self.mask_with_legend(text, &mut legend);
            items.push(MaskedText { masked_text, spans });
        }
        BatchMaskResult {
            items,
            legend: legend.legend,
        }
    }

    fn mask_with_legend(&self, text: &str, legend: &mut LegendState) -> (String, Vec<MaskSpan>) {
        if text.is_empty() || self.rules.is_empty() {
            return (text.to_string(), Vec::new());
        }
        let folded = fold_ascii_lowercase(text);
        debug_assert_eq!(folded.len(), text.len());

        let mut output = String::with_capacity(text.len());
        let mut spans: Vec<MaskSpan> = Vec::new();
        let mut cursor = 0usize;
        let mut search_from = 0usize;

        while search_from < text.len() {
            let Some(found) = self
                .automaton
                .leftmost_find_iter(&folded[search_from..])
                .next()
            else {
                break;
            };
            let start = search_from + found.start();

            let prev_ok = text[..start]
                .chars()
                .next_back()
                .is_none_or(|ch| !is_word_char(ch));
            if !prev_ok {
                search_from = next_char_boundary(text, start);
                continue;
            }

            // LeftmostLongest can pick a longer alias whose trailing boundary fails; walk the
            // precomputed strict-prefix fallback chain in O(1) per step.
            let mut candidate = Some(found.value());
            let mut chosen: Option<(usize, usize)> = None;
            while let Some(idx) = candidate {
                let rule = &self.rules[idx];
                let end = start + rule.pattern.len();
                let next_ok = text[end..]
                    .chars()
                    .next()
                    .is_none_or(|ch| !is_word_char(ch));
                if next_ok {
                    chosen = Some((idx, end));
                    break;
                }
                candidate = rule.shorter_prefix;
            }

            match chosen {
                Some((idx, end)) => {
                    let entity_idx = self.rules[idx].entity_idx;
                    let placeholder = legend
                        .placeholder_for(&self.entities, entity_idx)
                        .to_string();
                    let entity = &self.entities[entity_idx];
                    output.push_str(&text[cursor..start]);
                    output.push_str(&placeholder);
                    spans.push(MaskSpan {
                        matched: text[start..end].to_string(),
                        canonical_id: entity.canonical_id.clone(),
                        category: entity.category,
                        placeholder,
                        byte_start: start,
                        byte_end: end,
                    });
                    cursor = end;
                    search_from = end;
                }
                None => {
                    search_from = next_char_boundary(text, start);
                }
            }
        }

        output.push_str(&text[cursor..]);
        (output, spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const REGISTRY_JSON: &str = include_str!("../../../registries/entity_mask_dict.json");

    fn masker() -> EntityMasker {
        EntityMasker::from_json_str(REGISTRY_JSON).expect("public entity mask registry must load")
    }

    fn assert_spans_slice_exactly(input: &str, spans: &[MaskSpan]) {
        for span in spans {
            assert!(span.byte_start < span.byte_end);
            assert!(span.byte_end <= input.len());
            assert!(input.is_char_boundary(span.byte_start));
            assert!(input.is_char_boundary(span.byte_end));
            assert_eq!(&input[span.byte_start..span.byte_end], span.matched);
        }
    }

    #[test]
    fn loads_public_registry_and_masks_coreferenced_aliases() {
        let masker = masker();
        assert_eq!(masker.len(), 70);
        assert!(!masker.is_empty());
        assert_eq!(masker.rules.len(), 110);

        let input = "Bharatiya Janata Party said the Indian National Congress and NDA reacted. BJP's Channel NewsAsia report quoted CNA and Reuters.";
        let result = masker.mask(input);

        assert_eq!(
            result.masked_text,
            "[PARTY_1] said the [PARTY_2] and [PARTY_1] reacted. [PARTY_1]'s [OUTLET_A] report quoted [OUTLET_A] and [OUTLET_B]."
        );
        assert_eq!(result.spans.len(), 7);
        assert_spans_slice_exactly(input, &result.spans);
        assert_eq!(result.spans[0].matched, "Bharatiya Janata Party");
        assert_eq!(result.spans[0].canonical_id, "bjp");
        assert_eq!(result.spans[0].category, EntityCategory::Party);
        assert_eq!(result.spans[0].placeholder, "[PARTY_1]");
        assert_eq!(
            result.spans[0].byte_start,
            input.find("Bharatiya Janata Party").unwrap()
        );
        assert_eq!(result.spans[2].matched, "NDA");
        assert_eq!(result.spans[2].placeholder, "[PARTY_1]");
        assert_eq!(result.spans[3].matched, "BJP");
        assert_eq!(result.spans[3].placeholder, "[PARTY_1]");
        assert_eq!(result.spans[4].matched, "Channel NewsAsia");
        assert_eq!(result.spans[4].canonical_id, "cna");
        assert_eq!(result.spans[4].placeholder, "[OUTLET_A]");
        assert_eq!(result.spans[5].matched, "CNA");
        assert_eq!(result.spans[5].placeholder, "[OUTLET_A]");
        assert_eq!(result.spans[6].matched, "Reuters");
        assert_eq!(result.spans[6].placeholder, "[OUTLET_B]");

        assert_eq!(
            result.legend,
            vec![
                PlaceholderBinding {
                    placeholder: "[PARTY_1]".to_string(),
                    canonical_id: "bjp".to_string(),
                    category: EntityCategory::Party,
                },
                PlaceholderBinding {
                    placeholder: "[PARTY_2]".to_string(),
                    canonical_id: "inc".to_string(),
                    category: EntityCategory::Party,
                },
                PlaceholderBinding {
                    placeholder: "[OUTLET_A]".to_string(),
                    canonical_id: "cna".to_string(),
                    category: EntityCategory::Outlet,
                },
                PlaceholderBinding {
                    placeholder: "[OUTLET_B]".to_string(),
                    canonical_id: "reuters".to_string(),
                    category: EntityCategory::Outlet,
                },
            ]
        );
    }

    #[test]
    fn encounter_order_controls_placeholders_and_swaps_on_reordered_text() {
        let masker = masker();

        let first = masker.mask("BJP criticized INC.");
        assert_eq!(first.masked_text, "[PARTY_1] criticized [PARTY_2].");
        assert_eq!(first.legend[0].canonical_id, "bjp");
        assert_eq!(first.legend[1].canonical_id, "inc");

        let swapped = masker.mask("INC criticized BJP.");
        assert_eq!(swapped.masked_text, "[PARTY_1] criticized [PARTY_2].");
        assert_eq!(swapped.legend[0].canonical_id, "inc");
        assert_eq!(swapped.legend[1].canonical_id, "bjp");

        // Same text shape, same masked output: placeholder numbering reveals nothing about
        // which party is which.
        assert_eq!(first.masked_text, swapped.masked_text);
        assert_ne!(first.legend, swapped.legend);
    }

    #[test]
    fn mask_batch_shares_one_dynamic_legend_across_articles() {
        let masker = masker();
        let batch = masker.mask_batch(&[
            "BJP won in Karnataka, NDTV reported.",
            "The Indian National Congress responded; NDTV and PTI carried it; BJP declined.",
        ]);

        assert_eq!(batch.items.len(), 2);
        assert_eq!(
            batch.items[0].masked_text,
            "[PARTY_1] won in Karnataka, [OUTLET_A] reported."
        );
        assert_eq!(
            batch.items[1].masked_text,
            "The [PARTY_2] responded; [OUTLET_A] and [OUTLET_B] carried it; [PARTY_1] declined."
        );
        assert_spans_slice_exactly(
            "BJP won in Karnataka, NDTV reported.",
            &batch.items[0].spans,
        );
        assert_spans_slice_exactly(
            "The Indian National Congress responded; NDTV and PTI carried it; BJP declined.",
            &batch.items[1].spans,
        );

        let legend_pairs: Vec<(&str, &str)> = batch
            .legend
            .iter()
            .map(|binding| (binding.placeholder.as_str(), binding.canonical_id.as_str()))
            .collect();
        assert_eq!(
            legend_pairs,
            vec![
                ("[PARTY_1]", "bjp"),
                ("[OUTLET_A]", "ndtv"),
                ("[PARTY_2]", "inc"),
                ("[OUTLET_B]", "pti"),
            ]
        );
        // The second article reuses [PARTY_1] and [OUTLET_A] from the shared legend.
        assert_eq!(batch.items[1].spans[0].canonical_id, "inc");
        assert_eq!(batch.items[1].spans[0].placeholder, "[PARTY_2]");
        assert_eq!(batch.items[1].spans[1].canonical_id, "ndtv");
        assert_eq!(batch.items[1].spans[1].placeholder, "[OUTLET_A]");
        assert_eq!(batch.items[1].spans[2].canonical_id, "pti");
        assert_eq!(batch.items[1].spans[2].placeholder, "[OUTLET_B]");
        assert_eq!(batch.items[1].spans[3].canonical_id, "bjp");
        assert_eq!(batch.items[1].spans[3].placeholder, "[PARTY_1]");

        let empty = masker.mask_batch(&[]);
        assert!(empty.items.is_empty());
        assert!(empty.legend.is_empty());
    }

    #[test]
    fn outlet_placeholders_use_bijective_base26_letters() {
        assert_eq!(outlet_label(1), "A");
        assert_eq!(outlet_label(26), "Z");
        assert_eq!(outlet_label(27), "AA");
        assert_eq!(outlet_label(28), "AB");
        assert_eq!(outlet_label(52), "AZ");
        assert_eq!(outlet_label(53), "BA");
        assert_eq!(outlet_label(702), "ZZ");
        assert_eq!(outlet_label(703), "AAA");

        let entities: Vec<_> = (1..=28)
            .map(|i| {
                json!({
                    "canonical_id": format!("outlet_{i}"),
                    "category": "outlet",
                    "aliases": [format!("Out{i}")]
                })
            })
            .collect();
        let registry = json!({"version": 1, "entities": entities}).to_string();
        let masker = EntityMasker::from_json_str(&registry).expect("28 outlet registry");
        let text = (1..=28)
            .map(|i| format!("Out{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let result = masker.mask(&text);

        let expected_letters: Vec<String> = (1..=28).map(outlet_label).collect();
        let expected_text: String = expected_letters
            .iter()
            .map(|letters| format!("[OUTLET_{letters}]"))
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(result.masked_text, expected_text);
        assert_eq!(result.legend[0].placeholder, "[OUTLET_A]");
        assert_eq!(result.legend[25].placeholder, "[OUTLET_Z]");
        assert_eq!(result.legend[26].placeholder, "[OUTLET_AA]");
        assert_eq!(result.legend[27].placeholder, "[OUTLET_AB]");
        assert_eq!(result.legend[0].canonical_id, "outlet_1");
        assert_eq!(result.legend[27].canonical_id, "outlet_28");
    }

    #[test]
    fn leader_and_camp_categories_get_their_own_dynamic_counters() {
        let registry = json!({
            "version": 1,
            "entities": [
                {"canonical_id": "bjp", "category": "party", "aliases": ["BJP"]},
                {"canonical_id": "modi", "category": "leader", "aliases": ["Narendra Modi", "Modi"]},
                {"canonical_id": "right_wing", "category": "camp", "aliases": ["right-wing"]},
                {"canonical_id": "left_wing", "category": "camp", "aliases": ["left-wing"]}
            ]
        })
        .to_string();
        let masker = EntityMasker::from_json_str(&registry).expect("custom registry");

        let result =
            masker.mask("Modi of BJP called the left-wing group right-wing; Narendra Modi spoke.");
        assert_eq!(
            result.masked_text,
            "[LEADER_1] of [PARTY_1] called the [CAMP_1] group [CAMP_2]; [LEADER_1] spoke."
        );
        assert_eq!(result.spans.len(), 5);
        assert_eq!(result.legend.len(), 4);
        assert_eq!(result.legend[0].placeholder, "[LEADER_1]");
        assert_eq!(result.legend[1].placeholder, "[PARTY_1]");
        assert_eq!(result.legend[2].placeholder, "[CAMP_1]");
        assert_eq!(result.legend[3].placeholder, "[CAMP_2]");
    }

    #[test]
    fn unicode_indic_word_boundaries_and_coreference_are_enforced() {
        let registry = json!({
            "version": 1,
            "entities": [
                {
                    "canonical_id": "bjp",
                    "category": "party",
                    "aliases": ["भाजपा", "BJP"]
                }
            ]
        })
        .to_string();
        let masker = EntityMasker::from_json_str(&registry).expect("custom registry");

        let result = masker.mask("भाजपा। BJP-नीत");
        assert_eq!(result.masked_text, "[PARTY_1]। [PARTY_1]-नीत");
        assert_eq!(result.spans.len(), 2);
        assert_spans_slice_exactly("भाजपा। BJP-नीत", &result.spans);
        assert_eq!(result.spans[0].matched, "भाजपा");
        assert_eq!(result.spans[0].byte_start, 0);
        assert_eq!(result.spans[0].byte_end, "भाजपा".len());
        assert_eq!(result.spans[1].matched, "BJP");

        // Glued to following word characters: no match mid-word.
        for glued in ["भाजपावासी", "BJPs", "रामभाजपा"] {
            let untouched = masker.mask(glued);
            assert_eq!(untouched.masked_text, glued);
            assert!(untouched.spans.is_empty());
            assert!(untouched.legend.is_empty());
        }
    }

    #[test]
    fn strict_prefix_fallback_picks_shorter_boundary_valid_alias() {
        let registry = json!({
            "version": 1,
            "entities": [
                {"canonical_id": "assam_tribune", "category": "outlet", "aliases": ["Assam Tribune"]},
                {"canonical_id": "assam", "category": "party", "aliases": ["Assam"]}
            ]
        })
        .to_string();
        let masker = EntityMasker::from_json_str(&registry).expect("custom registry");

        let full = masker.mask("Assam Tribune");
        assert_eq!(full.masked_text, "[OUTLET_A]");
        assert_eq!(full.spans.len(), 1);
        assert_eq!(full.spans[0].canonical_id, "assam_tribune");

        // "Assam Tribune" is followed by a word char 's', so it fails the trailing boundary
        // and falls back to the strict prefix "Assam", which ends at a space boundary.
        let fallback = masker.mask("Assam Tribunes");
        assert_eq!(fallback.masked_text, "[PARTY_1] Tribunes");
        assert_eq!(fallback.spans.len(), 1);
        assert_eq!(fallback.spans[0].matched, "Assam");
        assert_eq!(fallback.spans[0].canonical_id, "assam");
        assert_eq!(fallback.legend.len(), 1);
    }

    #[test]
    fn rejects_invalid_registries() {
        assert!(matches!(
            EntityMasker::from_json_str("{"),
            Err(MaskerError::InvalidJson(_))
        ));

        let version_zero = json!({"version": 0, "entities": []}).to_string();
        assert_eq!(
            EntityMasker::from_json_str(&version_zero).unwrap_err(),
            MaskerError::UnsupportedVersion(0)
        );

        let empty_id = json!({
            "version": 1,
            "entities": [{"canonical_id": " ", "category": "party", "aliases": ["X"]}]
        })
        .to_string();
        assert_eq!(
            EntityMasker::from_json_str(&empty_id).unwrap_err(),
            MaskerError::EmptyCanonicalId
        );

        let duplicate_id = json!({
            "version": 1,
            "entities": [
                {"canonical_id": "a", "category": "party", "aliases": ["A1"]},
                {"canonical_id": "a", "category": "party", "aliases": ["A2"]}
            ]
        })
        .to_string();
        assert!(matches!(
            EntityMasker::from_json_str(&duplicate_id),
            Err(MaskerError::DuplicateCanonicalId(_))
        ));

        let empty_alias = json!({
            "version": 1,
            "entities": [{"canonical_id": "a", "category": "party", "aliases": [" "] }]
        })
        .to_string();
        assert!(matches!(
            EntityMasker::from_json_str(&empty_alias),
            Err(MaskerError::EmptyAlias { .. })
        ));

        let no_aliases = json!({
            "version": 1,
            "entities": [{"canonical_id": "a", "category": "party", "aliases": []}]
        })
        .to_string();
        assert!(matches!(
            EntityMasker::from_json_str(&no_aliases),
            Err(MaskerError::EmptyAlias { .. })
        ));

        let conflict = json!({
            "version": 1,
            "entities": [
                {"canonical_id": "a", "category": "party", "aliases": ["Shared"]},
                {"canonical_id": "b", "category": "outlet", "aliases": ["shared"]}
            ]
        })
        .to_string();
        assert!(matches!(
            EntityMasker::from_json_str(&conflict),
            Err(MaskerError::ConflictingAlias { .. })
        ));

        let invalid_category = json!({
            "version": 1,
            "entities": [{"canonical_id": "a", "category": "unknown", "aliases": ["A"]}]
        })
        .to_string();
        assert!(matches!(
            EntityMasker::from_json_str(&invalid_category),
            Err(MaskerError::InvalidJson(_))
        ));

        let err = EntityMasker::from_json_str(&version_zero).unwrap_err();
        assert!(err.to_string().contains("version: 0"));
        let _: &dyn std::error::Error = &err;

        // An empty entity list is valid and behaves as a no-op.
        let empty = EntityMasker::from_json_str(r#"{"version": 1, "entities": []}"#)
            .expect("empty registry");
        assert!(empty.is_empty());
        let result = empty.mask("BJP and INC");
        assert_eq!(result.masked_text, "BJP and INC");
        assert!(result.spans.is_empty());
        assert!(result.legend.is_empty());
    }

    #[test]
    fn public_registry_masks_political_leaders_parties_and_outlets_together() {
        let masker = masker();
        let input = "PM Modi and Donald Trump sign trade deal while Amit Shah targets SP and Congress in The Hindu";
        let result = masker.mask(input);

        assert_eq!(
            result.masked_text,
            "[LEADER_1] and [LEADER_2] sign trade deal while [LEADER_3] targets [PARTY_1] and [PARTY_2] in [OUTLET_A]"
        );
        assert_spans_slice_exactly(input, &result.spans);
        assert_eq!(result.spans.len(), 6);
        for span in &result.spans {
            assert!(
                !result.masked_text.contains(&span.matched),
                "raw alias '{}' leaked into masked text",
                span.matched
            );
        }
        for raw in [
            "PM Modi",
            "Donald Trump",
            "Amit Shah",
            "SP",
            "Congress",
            "The Hindu",
        ] {
            assert!(
                !result.masked_text.contains(raw),
                "raw alias '{raw}' leaked into masked text"
            );
        }
        assert!(result.legend.iter().any(|binding| {
            binding.placeholder == "[LEADER_1]"
                && binding.canonical_id == "narendra_modi"
                && binding.category == EntityCategory::Leader
        }));
        assert!(result.legend.iter().any(|binding| {
            binding.placeholder == "[LEADER_2]"
                && binding.canonical_id == "donald_trump"
                && binding.category == EntityCategory::Leader
        }));
        assert!(result.legend.iter().any(|binding| {
            binding.placeholder == "[LEADER_3]"
                && binding.canonical_id == "amit_shah"
                && binding.category == EntityCategory::Leader
        }));
        assert!(result.legend.iter().any(|binding| {
            binding.placeholder == "[PARTY_1]"
                && binding.canonical_id == "sp"
                && binding.category == EntityCategory::Party
        }));
        assert!(result.legend.iter().any(|binding| {
            binding.placeholder == "[PARTY_2]"
                && binding.canonical_id == "inc"
                && binding.category == EntityCategory::Party
        }));
        assert!(result.legend.iter().any(|binding| {
            binding.placeholder == "[OUTLET_A]"
                && binding.canonical_id == "the_hindu"
                && binding.category == EntityCategory::Outlet
        }));
    }

    #[test]
    fn mask_results_round_trip_through_serde_json() {
        let masker = masker();
        let result = masker.mask("BJP and NDTV");
        let json = serde_json::to_string(&result).expect("serialize mask result");
        let round_tripped: MaskResult =
            serde_json::from_str(&json).expect("deserialize mask result");
        assert_eq!(round_tripped, result);
        assert!(json.contains(r#""placeholder":"[PARTY_1]""#));
        assert!(json.contains(r#""category":"party""#));

        let batch = masker.mask_batch(&["BJP", "NDTV"]);
        let batch_json = serde_json::to_string(&batch).expect("serialize batch");
        let batch_round_tripped: BatchMaskResult =
            serde_json::from_str(&batch_json).expect("deserialize batch");
        assert_eq!(batch_round_tripped, batch);
    }
}
