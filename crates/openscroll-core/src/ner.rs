//! Deterministic, zero-LLM Stage 01 NER entity extractor and overlap merge guard.
//!
//! The multilingual clustering band `[0.80, 0.86)` only merges two articles when they
//! share at least one event-bearing entity (`|E_a ∩ E_c| >= 1`). Geographic mentions are
//! canonicalized through [`crate::geo::GeoNormalizer`], registered parties/leaders/camps
//! come from [`crate::masker::EntityMasker`] (outlets are deliberately excluded), and
//! capitalized proper-noun phrases, all-caps acronyms, and alphanumeric identifiers are
//! extracted deterministically from the remaining shelled text.

use std::cmp::Ordering;
use std::collections::HashSet;

use crate::geo::GeoNormalizer;
use crate::masker::{EntityCategory, EntityMasker};

/// Merge unconditionally at or above this cosine similarity.
pub const DEFAULT_CLUSTER_COSINE_HIGH: f32 = 0.86;
/// Lower cosine bound for the entity-overlap guarded merge band.
pub const DEFAULT_CLUSTER_COSINE_GUARDED: f32 = 0.80;
/// Minimum shared event-bearing entities required inside the guarded band.
pub const DEFAULT_MIN_ENTITY_OVERLAP: usize = 1;

/// Common English sentence-starter, function-word, day, month, and generic news
/// stopwords filtered when they appear as standalone capitalized tokens.
/// Sorted lexicographically (ASCII) for allocation-free binary search.
const STOPWORDS: &[&str] = &[
    "a",
    "about",
    "according",
    "across",
    "act",
    "actually",
    "after",
    "again",
    "against",
    "all",
    "also",
    "although",
    "always",
    "amid",
    "among",
    "an",
    "and",
    "another",
    "any",
    "april",
    "are",
    "around",
    "article",
    "as",
    "at",
    "august",
    "authorities",
    "authority",
    "back",
    "be",
    "been",
    "before",
    "being",
    "between",
    "both",
    "breaking",
    "but",
    "by",
    "can",
    "chapter",
    "city",
    "clause",
    "cold",
    "could",
    "court",
    "cyclone",
    "daily",
    "damage",
    "damaged",
    "damages",
    "day",
    "days",
    "death",
    "deaths",
    "december",
    "devastate",
    "devastated",
    "devastates",
    "did",
    "displace",
    "displaced",
    "displacement",
    "displaces",
    "do",
    "does",
    "during",
    "each",
    "earthquake",
    "eight",
    "either",
    "election",
    "elections",
    "evacuate",
    "evacuated",
    "evacuation",
    "evacuations",
    "even",
    "ever",
    "every",
    "exclusive",
    "explainer",
    "fall",
    "falls",
    "february",
    "first",
    "five",
    "flood",
    "floods",
    "for",
    "former",
    "four",
    "friday",
    "from",
    "general",
    "government",
    "govt",
    "had",
    "has",
    "have",
    "having",
    "he",
    "heatwave",
    "heavy",
    "her",
    "here",
    "hers",
    "him",
    "his",
    "hit",
    "hits",
    "how",
    "however",
    "hundred",
    "i",
    "if",
    "in",
    "indian",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "january",
    "july",
    "june",
    "just",
    "kill",
    "killed",
    "kills",
    "lands",
    "lash",
    "lashed",
    "lashes",
    "last",
    "latest",
    "leader",
    "leaders",
    "leave",
    "leaves",
    "live",
    "local",
    "major",
    "man",
    "many",
    "march",
    "may",
    "me",
    "media",
    "men",
    "metro",
    "might",
    "million",
    "minister",
    "monday",
    "monsoon",
    "month",
    "months",
    "more",
    "most",
    "must",
    "my",
    "national",
    "never",
    "new",
    "news",
    "next",
    "no",
    "nor",
    "not",
    "november",
    "now",
    "number",
    "october",
    "of",
    "off",
    "officials",
    "often",
    "old",
    "on",
    "once",
    "one",
    "only",
    "or",
    "order",
    "other",
    "our",
    "out",
    "over",
    "paragraph",
    "part",
    "parties",
    "party",
    "people",
    "photo",
    "photos",
    "police",
    "private",
    "public",
    "rain",
    "rains",
    "read",
    "relief",
    "report",
    "reportedly",
    "reports",
    "rescue",
    "residents",
    "resolution",
    "result",
    "results",
    "said",
    "saturday",
    "says",
    "schedule",
    "second",
    "section",
    "senior",
    "sept",
    "september",
    "several",
    "she",
    "should",
    "since",
    "six",
    "snarl",
    "snarls",
    "so",
    "some",
    "sources",
    "special",
    "state",
    "states",
    "still",
    "storm",
    "strike",
    "student",
    "students",
    "such",
    "sunday",
    "take",
    "takes",
    "ten",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "third",
    "this",
    "those",
    "thousand",
    "thousands",
    "three",
    "through",
    "thursday",
    "till",
    "to",
    "today",
    "toll",
    "top",
    "traffic",
    "trigger",
    "triggers",
    "tuesday",
    "two",
    "under",
    "unless",
    "until",
    "up",
    "updated",
    "upon",
    "us",
    "use",
    "video",
    "village",
    "villages",
    "was",
    "watch",
    "wave",
    "waves",
    "we",
    "weather",
    "wednesday",
    "week",
    "weeks",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "whose",
    "why",
    "will",
    "with",
    "without",
    "women",
    "workers",
    "would",
    "year",
    "years",
    "yes",
    "yesterday",
    "yet",
    "you",
    "your",
];

/// Recognized regulator/institution/agency acronyms mapped to `org:` keys.
/// Sorted ASCII for binary search.
const ORG_ACRONYMS: &[&str] = &[
    "ASEAN", "BSE", "CBI", "DGCA", "ED", "EU", "FSSAI", "HC", "IMD", "IMF", "IRDAI", "ISRO",
    "LIC", "MAS", "NATO", "NHAI", "NIA", "NPCI", "NSE", "NTPC", "ONGC", "PIB", "RBI", "SBI",
    "SC", "SEBI", "TRAI", "UIDAI", "UN", "UNESCO", "UNSC", "WHO", "WTO",
];

/// Capitalized keyword prefixes that bind to an immediately following number
/// (`Section 144`, `Phase 3`) to form a single event-bearing identifier entity.
const NUMBER_KEYWORDS: &[&str] = &[
    "act",
    "article",
    "bill",
    "chapter",
    "circular",
    "clause",
    "mission",
    "notification",
    "order",
    "paragraph",
    "part",
    "phase",
    "resolution",
    "rule",
    "schedule",
    "scheme",
    "section",
];

#[derive(Debug, Clone, Copy)]
struct Token<'a> {
    text: &'a str,
    start: usize,
    end: usize,
}

/// Deterministic Stage 01 entity extractor and overlap merge guard.
#[derive(Debug, Clone)]
pub struct EntityExtractor {
    geo: Option<GeoNormalizer>,
    masker: Option<EntityMasker>,
}

impl EntityExtractor {
    /// Builds an extractor from optional geo and entity-mask registries.
    pub fn new(geo: Option<GeoNormalizer>, masker: Option<EntityMasker>) -> Self {
        Self { geo, masker }
    }

    /// Extracts sorted, deduplicated normalized entity keys from a single text.
    ///
    /// Key prefixes:
    /// - `geo:<REGION>` for canonical geographic regions,
    /// - `party:<id>`, `leader:<id>`, `camp:<id>` for masker entities
    ///   (outlets are excluded by design so wire/source names cannot trigger merges),
    /// - `org:<acronym>` for known regulator/institution acronyms,
    /// - `ent:<normalized>` for proper-noun phrases, other acronyms, and
    ///   alphanumeric identifiers (`g20`, `cop29`, `section 144`, `phase 3`).
    pub fn extract(&self, text: &str) -> Vec<String> {
        let mut entities: Vec<String> = Vec::new();
        let mut geo_spans: Vec<(usize, usize)> = Vec::new();
        let mut masked_spans: Vec<(usize, usize)> = Vec::new();

        if let Some(geo) = &self.geo {
            let extraction = geo.extract(text);
            for region_id in &extraction.region_ids {
                // Top-level roots ("WORLD", "IN") would cause unrelated national
                // stories to collide inside the guarded similarity band.
                if is_broad_geo_root(region_id) {
                    continue;
                }
                entities.push(format!("geo:{region_id}"));
            }
            geo_spans.extend(
                extraction
                    .mentions
                    .iter()
                    .map(|mention| (mention.byte_start, mention.byte_end)),
            );
        }

        if let Some(masker) = &self.masker {
            let masked = masker.mask(text);
            for span in &masked.spans {
                masked_spans.push((span.byte_start, span.byte_end));
                match span.category {
                    EntityCategory::Outlet => {}
                    EntityCategory::Party => {
                        entities.push(format!("party:{}", span.canonical_id));
                    }
                    EntityCategory::Leader => {
                        entities.push(format!("leader:{}", span.canonical_id));
                    }
                    EntityCategory::Camp => {
                        entities.push(format!("camp:{}", span.canonical_id));
                    }
                }
            }
        }

        geo_spans.sort_unstable_by_key(|&(start, _)| start);
        masked_spans.sort_unstable_by_key(|&(start, _)| start);

        let tokens = tokenize(text);
        if !tokens.is_empty() {
            let geo_overlap = mark_overlaps(&tokens, &geo_spans);
            let mask_overlap = mark_overlaps(&tokens, &masked_spans);
            self.extract_shell_entities(
                text,
                &tokens,
                &geo_overlap,
                &mask_overlap,
                &mut entities,
            );
        }

        entities.sort_unstable();
        entities.dedup();
        entities
    }

    /// Extracts entities from a title and body text, returning one sorted deduplicated set.
    pub fn extract_article(&self, title: &str, body_text: &str) -> Vec<String> {
        let mut entities = self.extract(title);
        entities.extend(self.extract(body_text));
        entities.sort_unstable();
        entities.dedup();
        entities
    }

    fn extract_shell_entities(
        &self,
        text: &str,
        tokens: &[Token<'_>],
        geo_overlap: &[bool],
        mask_overlap: &[bool],
        entities: &mut Vec<String>,
    ) {
        let mut index = 0;
        while index < tokens.len() {
            if mask_overlap[index] {
                index += 1;
                continue;
            }
            let token_text = tokens[index].text;

            if is_all_digits(token_text) {
                index += 1;
                continue;
            }

            if is_acronym(token_text) {
                let is_org = is_org_acronym(token_text);
                if (!geo_overlap[index] || is_org) && !is_stopword(token_text) {
                    if is_org {
                        push_lower_key(entities, "org", token_text);
                    } else {
                        push_lower_key(entities, "ent", token_text);
                    }
                }
                index += 1;
                continue;
            }

            if is_alphanumeric_identifier(token_text) {
                if !geo_overlap[index] && !is_stopword(token_text) {
                    push_lower_key(entities, "ent", token_text);
                }
                index += 1;
                continue;
            }

            if is_capitalized_word(token_text) && !geo_overlap[index] {
                let mut run_end = index + 1;
                while run_end < tokens.len() {
                    if mask_overlap[run_end] || geo_overlap[run_end] {
                        break;
                    }
                    if !is_capitalized_word(tokens[run_end].text) {
                        break;
                    }
                    let gap = &text[tokens[run_end - 1].end..tokens[run_end].start];
                    if !gap.bytes().all(|b| b == b' ' || b == b'\t') {
                        break;
                    }
                    run_end += 1;
                }

                let mut number_suffix: Option<&str> = None;
                if run_end < tokens.len()
                    && !mask_overlap[run_end]
                    && !geo_overlap[run_end]
                    && is_all_digits(tokens[run_end].text)
                    && is_number_keyword(tokens[run_end - 1].text)
                {
                    let gap = &text[tokens[run_end - 1].end..tokens[run_end].start];
                    if gap.bytes().all(|b| b == b' ' || b == b'\t') {
                        number_suffix = Some(tokens[run_end].text);
                        run_end += 1;
                    }
                }

                let phrase_end = if number_suffix.is_some() {
                    run_end - 1
                } else {
                    run_end
                };
                if let Some(key) =
                    build_phrase_key(&tokens[index..phrase_end], number_suffix)
                {
                    entities.push(key);
                }
                index = run_end;
                continue;
            }

            index += 1;
        }
    }
}

fn is_broad_geo_root(code: &str) -> bool {
    matches!(code, "WORLD" | "IN" | "SEA")
}

fn push_lower_key(entities: &mut Vec<String>, prefix: &str, token: &str) {
    let mut key = String::with_capacity(prefix.len() + 1 + token.len());
    key.push_str(prefix);
    key.push(':');
    for ch in token.chars() {
        key.push(ch.to_ascii_lowercase());
    }
    entities.push(key);
}

fn build_phrase_key(
    tokens: &[Token<'_>],
    number_suffix: Option<&str>,
) -> Option<String> {
    let mut start = 0;
    while start < tokens.len() && is_leading_determiner(tokens[start].text) {
        start += 1;
    }
    if start >= tokens.len() {
        return None;
    }
    if number_suffix.is_none() && tokens[start..].iter().all(|t| is_stopword(t.text)) {
        return None;
    }
    let mut key = String::with_capacity(8);
    key.push_str("ent:");
    for (offset, token) in tokens[start..].iter().enumerate() {
        if offset > 0 {
            key.push(' ');
        }
        for ch in token.text.chars() {
            key.push(ch.to_ascii_lowercase());
        }
    }
    if let Some(suffix) = number_suffix {
        key.push(' ');
        key.push_str(suffix);
    }
    Some(key)
}

fn is_leading_determiner(token: &str) -> bool {
    const DETERMINERS: &[&str] = &["the", "a", "an", "this", "that", "these", "those"];
    DETERMINERS
        .iter()
        .any(|word| token.eq_ignore_ascii_case(word))
}

fn is_number_keyword(token: &str) -> bool {
    NUMBER_KEYWORDS
        .iter()
        .any(|keyword| token.eq_ignore_ascii_case(keyword))
}

fn index_of_stopword(token: &str) -> Result<usize, usize> {
    STOPWORDS.binary_search_by(|word| compare_ascii_case_insensitive(word, token))
}

fn is_stopword(token: &str) -> bool {
    index_of_stopword(token).is_ok()
}

fn compare_ascii_case_insensitive(a: &str, b: &str) -> Ordering {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let common = a_bytes.len().min(b_bytes.len());
    for index in 0..common {
        let left = a_bytes[index].to_ascii_lowercase();
        let right = b_bytes[index].to_ascii_lowercase();
        match left.cmp(&right) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    a_bytes.len().cmp(&b_bytes.len())
}

fn is_org_acronym(token: &str) -> bool {
    ORG_ACRONYMS.binary_search(&token).is_ok()
}

fn is_acronym(token: &str) -> bool {
    (2..=12).contains(&token.len())
        && token.bytes().all(|byte| byte.is_ascii_uppercase())
}

fn is_alphanumeric_identifier(token: &str) -> bool {
    if !(2..=12).contains(&token.len()) {
        return false;
    }
    let mut has_letter = false;
    let mut has_digit = false;
    for byte in token.bytes() {
        if byte.is_ascii_digit() {
            has_digit = true;
        } else if byte.is_ascii_uppercase() {
            has_letter = true;
        } else {
            return false;
        }
    }
    has_letter && has_digit
}

fn is_capitalized_word(token: &str) -> bool {
    if token.len() < 2 {
        return false;
    }
    let bytes = token.as_bytes();
    if !bytes[0].is_ascii_uppercase() {
        return false;
    }
    if !bytes.iter().all(|byte| byte.is_ascii_alphabetic()) {
        return false;
    }
    // All-caps tokens are acronyms, handled separately.
    bytes.iter().skip(1).any(|byte| byte.is_ascii_lowercase())
}

fn is_all_digits(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|byte| byte.is_ascii_digit())
}

fn tokenize(text: &str) -> Vec<Token<'_>> {
    let bytes = text.as_bytes();
    let mut tokens: Vec<Token<'_>> = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_alphanumeric() {
            let start = index;
            index += 1;
            while index < bytes.len() && bytes[index].is_ascii_alphanumeric() {
                index += 1;
            }
            tokens.push(Token {
                text: &text[start..index],
                start,
                end: index,
            });
        } else {
            index += 1;
        }
    }
    tokens
}

fn mark_overlaps(tokens: &[Token<'_>], spans: &[(usize, usize)]) -> Vec<bool> {
    let mut flags = vec![false; tokens.len()];
    if spans.is_empty() {
        return flags;
    }
    let mut span_index = 0;
    for (token_index, token) in tokens.iter().enumerate() {
        while span_index < spans.len() && spans[span_index].1 <= token.start {
            span_index += 1;
        }
        if span_index < spans.len() && spans[span_index].0 < token.end {
            flags[token_index] = true;
        }
    }
    flags
}

/// Counts distinct shared entity keys between `a` and `b`.
///
/// Uses an O(|a| + |b|) two-pointer merge walk when both slices are sorted (the
/// invariant of [`EntityExtractor::extract`]) and a hash-set fallback for unsorted
/// slices, so unsorted or duplicate-laden inputs are handled cleanly without panicking.
pub fn entity_overlap_count(a: &[String], b: &[String]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let sorted_a = a.windows(2).all(|pair| pair[0] <= pair[1]);
    let sorted_b = b.windows(2).all(|pair| pair[0] <= pair[1]);
    if sorted_a && sorted_b {
        let mut i = 0;
        let mut j = 0;
        let mut overlap = 0;
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    overlap += 1;
                    let matched = &a[i];
                    while i < a.len() && &a[i] == matched {
                        i += 1;
                    }
                    while j < b.len() && &b[j] == matched {
                        j += 1;
                    }
                }
            }
        }
        return overlap;
    }

    let set_a: HashSet<&str> = a.iter().map(String::as_str).collect();
    let mut seen_b: HashSet<&str> = HashSet::new();
    let mut overlap = 0;
    for key in b {
        let key_str = key.as_str();
        if set_a.contains(key_str) && seen_b.insert(key_str) {
            overlap += 1;
        }
    }
    overlap
}

/// Stage 01 cluster merge guard:
/// `cosine >= high_threshold || (cosine >= guarded_threshold && overlap >= min_overlap)`.
pub fn passes_merge_guard(
    cosine: f32,
    entities_a: &[String],
    entities_b: &[String],
    high_threshold: f32,
    guarded_threshold: f32,
    min_overlap: usize,
) -> bool {
    cosine >= high_threshold
        || (cosine >= guarded_threshold
            && entity_overlap_count(entities_a, entities_b) >= min_overlap)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GEO_JSON: &str = include_str!("../../../registries/geo_aliases.json");
    const MASK_JSON: &str = include_str!("../../../registries/entity_mask_dict.json");

    fn extractor() -> EntityExtractor {
        let geo = GeoNormalizer::from_json_str(GEO_JSON).expect("geo registry");
        let masker = EntityMasker::from_json_str(MASK_JSON).expect("mask registry");
        EntityExtractor::new(Some(geo), Some(masker))
    }

    #[test]
    fn multilingual_bengaluru_articles_share_canonical_geo_and_pass_band_guard() {
        let extractor = extractor();

        let english = extractor.extract_article(
            "Whitefield metro line opens in Bengaluru",
            "BMRCL said the new line connects Whitefield to central Bengaluru.",
        );
        let hindi = extractor.extract_article(
            "बेंगलुरु में मेट्रो सेवा शुरू",
            "अधिकारियों ने कहा कि व्हाइटफील्ड तक नई लाइन चालू हो गई है।",
        );
        let kannada = extractor.extract_article(
            "ಬೆಂಗಳೂರು ಮೆಟ್ರೋ ಉದ್ಘಾಟನೆ",
            "ಬೆಂಗಳೂರು ಮೆಟ್ರೋದ ಹೊಸ ಮಾರ್ಗ ಇಂದು ಆರಂಭವಾಗಿದೆ.",
        );
        let tamil = extractor.extract_article(
            "பெங்களூரு மெட்ரோ புதிய வழித்தடம்",
            "பெங்களூரு நகரில் புதிய மெட்ரோ சேவை தொடங்கியது.",
        );

        for entities in [&english, &hindi, &kannada, &tamil] {
            assert!(
                entities.iter().any(|key| key == "geo:IN-KA-BLR"),
                "missing geo:IN-KA-BLR in {entities:?}"
            );
            assert!(entities.windows(2).all(|pair| pair[0] < pair[1]));
        }

        for other in [&hindi, &kannada, &tamil] {
            let overlap = entity_overlap_count(&english, other);
            assert!(overlap >= 1, "expected shared entities with {other:?}");
            assert!(passes_merge_guard(
                0.82,
                &english,
                other,
                DEFAULT_CLUSTER_COSINE_HIGH,
                DEFAULT_CLUSTER_COSINE_GUARDED,
                DEFAULT_MIN_ENTITY_OVERLAP
            ));
        }

        // The exact lower edge of the guarded band with shared entities merges.
        assert!(passes_merge_guard(
            DEFAULT_CLUSTER_COSINE_GUARDED,
            &english,
            &hindi,
            DEFAULT_CLUSTER_COSINE_HIGH,
            DEFAULT_CLUSTER_COSINE_GUARDED,
            DEFAULT_MIN_ENTITY_OVERLAP
        ));
        assert!(!passes_merge_guard(
            0.799,
            &english,
            &hindi,
            DEFAULT_CLUSTER_COSINE_HIGH,
            DEFAULT_CLUSTER_COSINE_GUARDED,
            DEFAULT_MIN_ENTITY_OVERLAP
        ));
    }

    #[test]
    fn flood_stories_in_different_states_have_zero_overlap_and_are_rejected_at_082() {
        let extractor = extractor();

        let assam = extractor.extract_article(
            "Assam floods displace thousands",
            "Heavy rain in Guwahati forced residents to move to relief camps.",
        );
        let kerala = extractor.extract_article(
            "Kerala floods trigger evacuations",
            "Record rainfall in Kochi and Thiruvananthapuram prompted rescue teams to act.",
        );

        assert!(
            assam.iter().any(|key| key == "geo:IN-AS"),
            "Assam entities: {assam:?}"
        );
        assert!(
            kerala.iter().any(|key| key == "geo:IN-KL"),
            "Kerala entities: {kerala:?}"
        );
        assert_eq!(entity_overlap_count(&assam, &kerala), 0);
        assert!(!passes_merge_guard(
            0.82,
            &assam,
            &kerala,
            DEFAULT_CLUSTER_COSINE_HIGH,
            DEFAULT_CLUSTER_COSINE_GUARDED,
            DEFAULT_MIN_ENTITY_OVERLAP
        ));
        assert!(!passes_merge_guard(
            0.859,
            &assam,
            &kerala,
            DEFAULT_CLUSTER_COSINE_HIGH,
            DEFAULT_CLUSTER_COSINE_GUARDED,
            DEFAULT_MIN_ENTITY_OVERLAP
        ));
        // Above the high threshold, zero overlap still merges.
        assert!(passes_merge_guard(
            DEFAULT_CLUSTER_COSINE_HIGH,
            &assam,
            &kerala,
            DEFAULT_CLUSTER_COSINE_HIGH,
            DEFAULT_CLUSTER_COSINE_GUARDED,
            DEFAULT_MIN_ENTITY_OVERLAP
        ));
        assert!(passes_merge_guard(
            0.87,
            &assam,
            &kerala,
            DEFAULT_CLUSTER_COSINE_HIGH,
            DEFAULT_CLUSTER_COSINE_GUARDED,
            DEFAULT_MIN_ENTITY_OVERLAP
        ));
    }

    #[test]
    fn outlet_names_are_excluded_from_merge_entities() {
        let extractor = extractor();
        let article_a = extractor.extract(
            "BJP leader criticized the plan, PTI reported. Reuters and The Hindu also carried the story.",
        );
        let article_b = extractor.extract(
            "Opposition MLAs walked out in Mumbai, PTI reported. Reuters and The Hindu carried it.",
        );

        assert!(article_a.iter().any(|key| key == "party:bjp"));
        for entities in [&article_a, &article_b] {
            for forbidden in ["pti", "reuters", "hindu", "outlet"] {
                assert!(
                    !entities.iter().any(|key| key.contains(forbidden)),
                    "outlet leaked into entities: {entities:?}"
                );
            }
        }
        assert_eq!(entity_overlap_count(&article_a, &article_b), 0);
        assert!(!passes_merge_guard(
            0.83,
            &article_a,
            &article_b,
            DEFAULT_CLUSTER_COSINE_HIGH,
            DEFAULT_CLUSTER_COSINE_GUARDED,
            DEFAULT_MIN_ENTITY_OVERLAP
        ));
    }

    #[test]
    fn extracts_acronyms_institutions_identifiers_and_proper_nouns() {
        let extractor = extractor();
        let entities = extractor.extract(
            "The RBI, IMD and NPCI directed banks while BMRCL and BBMP worked in Whitefield. Phase 3 of Section 144 and G20 and COP29 were discussed by the Supreme Court, SC and HC.",
        );

        for expected in [
            "org:imd",
            "org:rbi",
            "org:npci",
            "org:sc",
            "org:hc",
            "ent:bmrcl",
            "ent:bbmp",
            "ent:whitefield",
            "ent:phase 3",
            "ent:section 144",
            "ent:g20",
            "ent:cop29",
            "ent:supreme court",
        ] {
            assert!(
                entities.iter().any(|key| key == expected),
                "missing {expected} in {entities:?}"
            );
        }
        assert!(entities.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn standalone_stopwords_days_and_months_are_filtered() {
        let extractor = extractor();
        let entities = extractor.extract(
            "Updated: On Monday in January, the police and court said government officials and sources confirmed it. Breaking news from Police and Court.",
        );
        for stopword in [
            "ent:updated",
            "ent:monday",
            "ent:january",
            "ent:police",
            "ent:court",
            "ent:government",
            "ent:officials",
            "ent:sources",
            "ent:breaking",
            "ent:the",
        ] {
            assert!(
                !entities.iter().any(|key| key == stopword),
                "{stopword} should be filtered from {entities:?}"
            );
        }
    }

    #[test]
    fn entity_overlap_count_handles_sorted_unsorted_duplicates_and_empty() {
        let sorted_a = vec![
            "geo:IN-KA-BLR".to_string(),
            "org:rbi".to_string(),
            "org:rbi".to_string(),
        ];
        let sorted_b = vec![
            "org:rbi".to_string(),
            "party:bjp".to_string(),
        ];
        assert_eq!(entity_overlap_count(&sorted_a, &sorted_b), 1);

        let unsorted_a = vec![
            "party:bjp".to_string(),
            "geo:IN-KA-BLR".to_string(),
            "party:bjp".to_string(),
        ];
        let unsorted_b = vec![
            "party:bjp".to_string(),
            "org:rbi".to_string(),
        ];
        assert_eq!(entity_overlap_count(&unsorted_a, &unsorted_b), 1);
        let empty: Vec<String> = Vec::new();
        assert_eq!(entity_overlap_count(&sorted_a, &empty), 0);
        assert_eq!(entity_overlap_count(&empty, &sorted_b), 0);

        assert!(passes_merge_guard(
            0.86,
            &empty,
            &empty,
            DEFAULT_CLUSTER_COSINE_HIGH,
            DEFAULT_CLUSTER_COSINE_GUARDED,
            DEFAULT_MIN_ENTITY_OVERLAP
        ));
        assert!(!passes_merge_guard(
            0.85,
            &empty,
            &empty,
            DEFAULT_CLUSTER_COSINE_HIGH,
            DEFAULT_CLUSTER_COSINE_GUARDED,
            DEFAULT_MIN_ENTITY_OVERLAP
        ));
    }

    #[test]
    fn extract_article_merges_title_and_body_and_dedups() {
        let extractor = extractor();
        let entities = extractor.extract_article(
            "RBI keeps rates steady",
            "The RBI said inflation in Bengaluru remained elevated.",
        );
        assert!(entities.iter().any(|key| key == "org:rbi"));
        assert!(entities.iter().any(|key| key == "geo:IN-KA-BLR"));
        assert_eq!(
            entities.iter().filter(|key| key.as_str() == "org:rbi").count(),
            1
        );
        assert!(entities.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn static_binary_search_tables_are_strictly_sorted() {
        assert!(STOPWORDS.windows(2).all(|w| w[0] < w[1]));
        assert!(ORG_ACRONYMS.windows(2).all(|w| w[0] < w[1]));
    }
}
