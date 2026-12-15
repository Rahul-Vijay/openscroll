//! Stage 03 deterministic verification helpers:
//! 1. 100% numeric fidelity lint (every digit token in summary must exist in sources)
//! 2. Loaded-verb neutralizer pass

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::fmt;

use daachorse::{CharwiseDoubleArrayAhoCorasick, CharwiseDoubleArrayAhoCorasickBuilder, MatchKind};
use serde::{Deserialize, Serialize};

/// Extracts every numeric token (digits with optional decimal/comma separators) from text.
pub fn extract_numeric_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() || ((ch == '.' || ch == ',') && !cur.is_empty()) {
            cur.push(ch);
        } else if !cur.is_empty() {
            let trimmed = cur.trim_end_matches(['.', ',']);
            if !trimmed.is_empty() {
                out.push(trimmed.replace(',', ""));
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        let trimmed = cur.trim_end_matches(['.', ',']);
        if !trimmed.is_empty() {
            out.push(trimmed.replace(',', ""));
        }
    }
    out
}

/// Returns `Ok(())` if every number in `summary` appears verbatim in at least one source text,
/// otherwise returns `Err(ungrounded_numbers)`.
pub fn verify_numeric_fidelity(summary: &str, sources: &[&str]) -> Result<(), Vec<String>> {
    let mut grounded = HashSet::new();
    for src in sources {
        for tok in extract_numeric_tokens(src) {
            grounded.insert(tok);
        }
    }
    let missing: Vec<String> = extract_numeric_tokens(summary)
        .into_iter()
        .filter(|tok| !grounded.contains(tok))
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}

/// Enforces the strict 50–60 word card budget (configurable bounds).
#[inline]
pub fn check_word_budget(
    summary: &str,
    min_words: usize,
    max_words: usize,
) -> Result<usize, usize> {
    let count = summary.split_whitespace().count();
    if count >= min_words && count <= max_words {
        Ok(count)
    } else {
        Err(count)
    }
}

/// Errors returned while constructing a [`Neutralizer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NeutralizerError {
    /// The registry JSON was malformed or did not contain a `replacements` map.
    InvalidJson(String),
    /// A rule was supplied with an empty source phrase.
    EmptyPattern,
    /// The underlying double-array Aho-Corasick automaton rejected the rule set.
    Automaton(String),
}

impl fmt::Display for NeutralizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(message) => {
                write!(f, "invalid neutral-verb registry JSON: {message}")
            }
            Self::EmptyPattern => f.write_str("neutral-verb rule pattern must not be empty"),
            Self::Automaton(message) => {
                write!(f, "failed to build neutral-verb automaton: {message}")
            }
        }
    }
}

impl std::error::Error for NeutralizerError {}

/// One rule application recorded against byte offsets in the original input text.
///
/// `matched` is always the exact original slice `input[byte_start..byte_end]`, and
/// `replacement` is the exact string inserted in its place (including casing adaptation).
/// This makes the trace replayable for Glass-Box audit views.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedReplacement {
    pub matched: String,
    pub replacement: String,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Result of a single deterministic neutralization pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeutralizeResult {
    pub text: String,
    pub applied: Vec<AppliedReplacement>,
}

#[derive(Debug, Clone)]
struct Rule {
    /// ASCII-lowercased source phrase used for case-insensitive matching.
    pattern: String,
    /// Exact replacement string as stored in the registry.
    replacement: String,
    /// Number of Unicode scalar values in `pattern` (longest-match priority key).
    char_len: usize,
    /// Index of the longest other rule whose `pattern` is a strict prefix of this one.
    shorter_prefix: Option<usize>,
}

/// Deterministic loaded-verb / clickbait neutralizer backed by a double-array Aho-Corasick
/// automaton (`daachorse`).
///
/// Matching is ASCII case-insensitive and uses leftmost-longest priority among rules that
/// satisfy Unicode word boundaries (`!prev.is_alphanumeric() && !next.is_alphanumeric()`).
/// Replacement is single-pass: inserted text is never rescanned.
#[derive(Clone)]
pub struct Neutralizer {
    automaton: CharwiseDoubleArrayAhoCorasick<usize>,
    /// Rules sorted by descending char length, then lexicographically for deterministic ties.
    rules: Vec<Rule>,
}

impl fmt::Debug for Neutralizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Neutralizer")
            .field("rules", &self.rules.len())
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct NeutralVerbsRegistry {
    replacements: BTreeMap<String, String>,
}

impl Neutralizer {
    /// Parses the public `registries/neutral_verbs.json` payload and builds a neutralizer.
    pub fn from_json_str(json: &str) -> Result<Self, NeutralizerError> {
        let registry: NeutralVerbsRegistry = serde_json::from_str(json)
            .map_err(|err| NeutralizerError::InvalidJson(err.to_string()))?;
        Self::from_rules(registry.replacements)
    }

    /// Builds a neutralizer from `(pattern, replacement)` pairs.
    ///
    /// Patterns are normalized with ASCII lowercasing and collected into a sorted map, so the
    /// automaton layout and rule ordering are deterministic. If multiple patterns differ only by
    /// ASCII case, the last one encountered wins.
    pub fn from_rules<I>(rules: I) -> Result<Self, NeutralizerError>
    where
        I: IntoIterator<Item = (String, String)>,
    {
        let mut normalized = BTreeMap::new();
        for (pattern, replacement) in rules {
            let folded = fold_ascii_lowercase(&pattern);
            if folded.is_empty() {
                return Err(NeutralizerError::EmptyPattern);
            }
            normalized.insert(folded.into_owned(), replacement);
        }

        let mut rules: Vec<Rule> = normalized
            .into_iter()
            .map(|(pattern, replacement)| Rule {
                char_len: pattern.chars().count(),
                pattern,
                replacement,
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
                .map_err(|err| NeutralizerError::Automaton(err.to_string()))?;

        Ok(Self { automaton, rules })
    }

    /// Returns the number of loaded replacement rules.
    #[inline]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Returns `true` when no replacement rules are loaded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Neutralizes loaded verbs and clickbait phrases in `text` in a single left-to-right pass.
    ///
    /// ASCII-only case folding is used for matching. That folds one Unicode scalar to exactly one
    /// Unicode scalar, so `fold_ascii_lowercase` preserves both UTF-8 byte length and every char
    /// boundary. Byte offsets produced by the charwise automaton over the folded text are therefore
    /// valid byte offsets into the original text, even when it contains `₹`, Devanagari, Tamil,
    /// curly quotes, or other multi-byte characters.
    ///
    /// Replacement casing follows the matched phrase: all-caps phrases (two or more ASCII letters,
    /// e.g. `BIG SHOCK`) are de-shouted to a capitalized first character at sentence starts and
    /// keep the registered lowercase replacement mid-sentence; phrases starting with an uppercase
    /// ASCII letter produce a capitalized first character; everything else stays lowercase as
    /// registered.
    pub fn neutralize(&self, text: &str) -> NeutralizeResult {
        if self.rules.is_empty() || text.is_empty() {
            return NeutralizeResult {
                text: text.to_string(),
                applied: Vec::new(),
            };
        }

        let folded = fold_ascii_lowercase(text);
        debug_assert_eq!(folded.len(), text.len());

        let mut output = String::with_capacity(text.len());
        let mut applied = Vec::new();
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

            // Leading Unicode word boundary: reject when the preceding scalar is alphanumeric,
            // e.g. the "slams" inside "grandslams".
            let prev_ok = text[..start]
                .chars()
                .next_back()
                .is_none_or(|ch| !ch.is_alphanumeric());
            if !prev_ok {
                // Skip only this scalar so a later or nested valid match is still found.
                search_from = next_char_boundary(text, start);
                continue;
            }

            // LeftmostLongest gives the earliest candidate start and its longest pattern there.
            // That longest pattern can still fail the trailing boundary (e.g. "blasted backs..."
            // or "blasted backwards"), so walk the precomputed strict-prefix chain in O(1) per
            // fallback until a shorter rule at the same start passes the boundary check.
            let mut candidate = Some(found.value());
            let mut chosen: Option<(&Rule, usize)> = None;
            while let Some(idx) = candidate {
                let rule = &self.rules[idx];
                let end = start + rule.pattern.len();
                let next_ok = text[end..]
                    .chars()
                    .next()
                    .is_none_or(|ch| !ch.is_alphanumeric());
                if next_ok {
                    chosen = Some((rule, end));
                    break;
                }
                candidate = rule.shorter_prefix;
            }

            match chosen {
                Some((rule, end)) => {
                    output.push_str(&text[cursor..start]);
                    let matched = &text[start..end];
                    let replacement = apply_case_style(text, start, matched, &rule.replacement);
                    output.push_str(&replacement);
                    applied.push(AppliedReplacement {
                        matched: matched.to_string(),
                        replacement,
                        byte_start: start,
                        byte_end: end,
                    });
                    cursor = end;
                    search_from = end;
                }
                None => {
                    // No boundary-valid rule at this start; advance by one scalar so an inner
                    // or later valid match is not swallowed by the rejected candidate.
                    search_from = next_char_boundary(text, start);
                }
            }
        }

        output.push_str(&text[cursor..]);
        NeutralizeResult {
            text: output,
            applied,
        }
    }
}

/// ASCII-only lowercase folding. Each input scalar maps to exactly one output scalar of the same
/// UTF-8 byte width, so byte offsets into the folded string equal byte offsets into the original.
/// Borrows `input` without allocating when it contains no ASCII uppercase bytes.
#[inline]
fn fold_ascii_lowercase(input: &str) -> Cow<'_, str> {
    if !input.bytes().any(|b| b.is_ascii_uppercase()) {
        return Cow::Borrowed(input);
    }
    Cow::Owned(input.chars().map(|ch| ch.to_ascii_lowercase()).collect())
}

/// Returns the byte index immediately after the scalar starting at `index` (a char boundary).
#[inline]
fn next_char_boundary(text: &str, index: usize) -> usize {
    index + text[index..].chars().next().map_or(1, char::len_utf8)
}

/// Returns `true` when a match at byte offset `start` begins a sentence: there is no preceding
/// non-whitespace scalar, the preceding non-whitespace scalar is sentence punctuation, or a
/// newline separates it from the previous line.
fn starts_sentence(text: &str, start: usize) -> bool {
    for ch in text[..start].chars().rev() {
        if ch == '\n' {
            return true;
        }
        if ch.is_whitespace() {
            continue;
        }
        return matches!(ch, '.' | '!' | '?' | ':' | ';' | '—');
    }
    true
}

/// Adapts a replacement to the casing style of the matched source phrase:
/// - all-caps phrase (2+ ASCII letters, all uppercase, e.g. "BIG SHOCK"): de-shout by
///   capitalizing only the first character at sentence starts, otherwise keep the registered
///   lowercase replacement
/// - phrase starting with an uppercase ASCII letter (e.g. "Slammed") -> capitalize first char
/// - otherwise -> replacement as stored (already lowercase in the registry)
fn apply_case_style(text: &str, start: usize, matched: &str, replacement: &str) -> String {
    let mut ascii_letter_count = 0usize;
    let mut all_ascii_upper = true;
    let mut starts_upper = false;
    let mut first = true;
    for ch in matched.chars() {
        if first {
            starts_upper = ch.is_ascii_uppercase();
            first = false;
        }
        if ch.is_ascii_alphabetic() {
            ascii_letter_count += 1;
            if !ch.is_ascii_uppercase() {
                all_ascii_upper = false;
            }
        }
    }

    let all_caps = ascii_letter_count > 1 && all_ascii_upper;
    if all_caps {
        return if starts_sentence(text, start) {
            capitalize_first(replacement)
        } else {
            replacement.to_string()
        };
    }

    if starts_upper {
        return capitalize_first(replacement);
    }

    replacement.to_string()
}

/// Uppercases the first scalar of `text` and keeps the remainder unchanged.
fn capitalize_first(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => {
            let mut out: String = first.to_uppercase().collect();
            out.push_str(chars.as_str());
            out
        }
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_lint_passes_grounded_and_rejects_hallucinated_digits() {
        let sources = [
            "NPCI clarified that personal bank-to-bank UPI transfers remain free; 1.1% applies only to PPI wallet merchant transactions above ₹2,000.",
        ];
        let good = "Personal UPI transfers remain free. The 1.1% fee applies only to prepaid wallet merchant payments above ₹2,000.";
        let hallucinated =
            "Personal UPI transfers will face a 2% charge above ₹5,000 starting next month.";

        assert!(verify_numeric_fidelity(good, &sources).is_ok());
        let err = verify_numeric_fidelity(hallucinated, &sources).unwrap_err();
        assert_eq!(err, vec!["2", "5000"]);
    }

    const REGISTRY_JSON: &str = include_str!("../../../registries/neutral_verbs.json");

    fn registry() -> Neutralizer {
        Neutralizer::from_json_str(REGISTRY_JSON).expect("public registry must load")
    }

    /// Every applied trace entry must slice the original input exactly and point at a char boundary.
    fn assert_trace_is_exact(input: &str, result: &NeutralizeResult) {
        for item in &result.applied {
            assert!(item.byte_start < item.byte_end);
            assert!(input.is_char_boundary(item.byte_start));
            assert!(input.is_char_boundary(item.byte_end));
            assert_eq!(&input[item.byte_start..item.byte_end], item.matched);
            assert!(item.byte_end <= input.len());
        }
    }

    #[test]
    fn loads_public_registry_json_and_replaces_loaded_verbs() {
        let neutralizer = registry();
        assert_eq!(neutralizer.len(), 15);
        assert!(!neutralizer.is_empty());

        let input = "The minister slams the opposition after the Centre ripped into the bill.";
        let result = neutralizer.neutralize(input);

        assert_eq!(
            result.text,
            "The minister criticizes the opposition after the Centre criticized the bill."
        );
        assert_eq!(result.applied.len(), 2);
        assert_eq!(result.applied[0].matched, "slams");
        assert_eq!(result.applied[0].replacement, "criticizes");
        assert_eq!(result.applied[0].byte_start, input.find("slams").unwrap());
        assert_eq!(
            result.applied[0].byte_end,
            input.find("slams").unwrap() + "slams".len()
        );
        assert_eq!(result.applied[1].matched, "ripped into");
        assert_eq!(result.applied[1].replacement, "criticized");
        assert_trace_is_exact(input, &result);
    }

    #[test]
    fn longest_match_priority_prefers_blasted_back_over_blasted() {
        let neutralizer = registry();
        let input = "The spokesperson blasted back at reporters.";
        let result = neutralizer.neutralize(input);

        assert_eq!(result.text, "The spokesperson responded at reporters.");
        assert_eq!(result.applied.len(), 1);
        assert_eq!(result.applied[0].matched, "blasted back");
        assert_eq!(result.applied[0].replacement, "responded");
        assert_eq!(
            result.applied[0].byte_start,
            input.find("blasted back").unwrap()
        );
        assert_eq!(
            result.applied[0].byte_end,
            input.find("blasted back").unwrap() + "blasted back".len()
        );
        assert_trace_is_exact(input, &result);
    }

    #[test]
    fn rejected_longest_candidate_falls_back_to_shorter_boundary_valid_rule() {
        let neutralizer = registry();

        // "blasted back" is followed by an alphanumeric 'w', so it fails the trailing word
        // boundary; the shorter "blasted" still ends at a word boundary and must win.
        let result = neutralizer.neutralize("Officials blasted backwards on the plan.");
        assert_eq!(result.text, "Officials opposed backwards on the plan.");
        assert_eq!(result.applied.len(), 1);
        assert_eq!(result.applied[0].matched, "blasted");
        assert_eq!(result.applied[0].replacement, "opposed");

        let standalone = neutralizer.neutralize("The plan was blasted by activists.");
        assert_eq!(standalone.text, "The plan was opposed by activists.");
    }

    #[test]
    fn word_boundaries_protect_embedded_tokens_and_allow_punctuation() {
        let neutralizer = registry();

        // "slams" inside "grandslams" is preceded by an alphanumeric and must stay untouched;
        // "Islamabad" and "BigShock" are left alone as well.
        let untouched = "Islamabad grandslams BigShock";
        let result = neutralizer.neutralize(untouched);
        assert_eq!(result.text, untouched);
        assert!(result.applied.is_empty());

        let embedded = neutralizer.neutralize("Islamabad slams the move; grandslams remain.");
        assert_eq!(
            embedded.text,
            "Islamabad criticizes the move; grandslams remain."
        );
        assert_eq!(embedded.applied.len(), 1);
        assert_eq!(embedded.applied[0].matched, "slams");

        // Punctuation and symbols are not alphanumeric, so they delimit valid matches.
        let delimited = neutralizer.neutralize("(Slammed) \"slams\" — blasted!");
        assert_eq!(delimited.text, "(Criticized) \"criticizes\" — opposed!");
        assert_eq!(delimited.applied.len(), 3);
    }

    #[test]
    fn unicode_word_boundaries_block_matches_glued_to_non_ascii_letters() {
        let neutralizer = registry();
        // Devanagari 'म' is alphanumeric, so the first "slammed" is embedded in a word.
        // ASCII hyphens are not alphanumeric, so both hyphen-delimited copies are replaced.
        let input = "रामslammed और slammed-then-slammed";
        let result = neutralizer.neutralize(input);

        assert_eq!(result.text, "रामslammed और criticized-then-criticized");
        assert_eq!(result.applied.len(), 2);
        assert_trace_is_exact(input, &result);
    }

    #[test]
    fn case_insensitive_clickbait_is_neutralized_with_readable_casing() {
        let neutralizer = registry();
        let input = "BIG SHOCK! Parliament RAMS THROUGH bill";
        let result = neutralizer.neutralize(input);

        assert_eq!(result.text, "Update! Parliament passes bill");
        assert_eq!(result.applied.len(), 2);
        assert_eq!(result.applied[0].matched, "BIG SHOCK");
        assert_eq!(result.applied[0].replacement, "Update");
        assert_eq!(
            result.applied[0].byte_start,
            input.find("BIG SHOCK").unwrap()
        );
        assert_eq!(result.applied[1].matched, "RAMS THROUGH");
        assert_eq!(result.applied[1].replacement, "passes");
        assert_trace_is_exact(input, &result);

        assert_eq!(
            neutralizer.neutralize("Slammed by critics").text,
            "Criticized by critics"
        );
        assert_eq!(
            neutralizer.neutralize("SLAMMED by critics").text,
            "Criticized by critics"
        );
        assert_eq!(
            neutralizer.neutralize("Masterstroke or massive blow?").text,
            "Policy move or setback?"
        );
    }

    #[test]
    fn nested_prefix_fallback_chain_resolves_in_one_pass() {
        let neutralizer = Neutralizer::from_rules(vec![
            ("blast back now".to_string(), "responded".to_string()),
            ("blast back".to_string(), "answered".to_string()),
            ("blast".to_string(), "hit".to_string()),
            ("unrelated".to_string(), "other".to_string()),
        ])
        .expect("valid nested prefix rules");

        let result = neutralizer.neutralize("They blast backwards");
        assert_eq!(result.text, "They hit backwards");
        assert_eq!(result.applied.len(), 1);
        assert_eq!(result.applied[0].matched, "blast");
        assert_eq!(result.applied[0].replacement, "hit");

        // Sanity-check the full chain still prefers the longest boundary-valid prefix.
        assert_eq!(
            neutralizer.neutralize("They blast back now").text,
            "They responded"
        );
        assert_eq!(
            neutralizer.neutralize("They blast back then").text,
            "They answered then"
        );
    }

    #[test]
    fn mixed_multibyte_utf8_text_is_handled_without_index_drift() {
        let neutralizer = registry();
        let input = "₹2,000 விலை உயர்வு: Centre slammed over ‘masterstroke’; राहुल ने कहा ‘big shock’ — netizens react!";
        let result = neutralizer.neutralize(input);

        assert_eq!(
            result.text,
            "₹2,000 விலை உயர்வு: Centre criticized over ‘policy move’; राहुल ने कहा ‘update’ — public reaction!"
        );
        assert_eq!(result.applied.len(), 4);
        assert_eq!(result.applied[0].matched, "slammed");
        assert_eq!(result.applied[0].replacement, "criticized");
        assert_eq!(
            result.applied[0].byte_start,
            input.find("slammed").expect("ASCII needle in UTF-8 text")
        );
        assert_eq!(
            result.applied[0].byte_end,
            result.applied[0].byte_start + "slammed".len()
        );
        assert_eq!(result.applied[1].matched, "masterstroke");
        assert_eq!(result.applied[1].replacement, "policy move");
        assert_eq!(result.applied[2].matched, "big shock");
        assert_eq!(result.applied[2].replacement, "update");
        assert_eq!(result.applied[3].matched, "netizens react");
        assert_eq!(result.applied[3].replacement, "public reaction");
        assert_trace_is_exact(input, &result);
    }

    #[test]
    fn non_matching_text_is_returned_unchanged_with_empty_trace() {
        let neutralizer = registry();
        let input =
            "Parliament passed the bill after a lengthy debate; ₹2,000 crore was allocated.";
        let result = neutralizer.neutralize(input);

        assert_eq!(result.text, input);
        assert!(result.applied.is_empty());
        assert_eq!(
            result,
            NeutralizeResult {
                text: input.to_string(),
                applied: Vec::new(),
            }
        );

        let empty = neutralizer.neutralize("");
        assert_eq!(empty.text, "");
        assert!(empty.applied.is_empty());
    }

    #[test]
    fn from_rules_is_deterministic_case_insensitive_and_single_pass() {
        let neutralizer = Neutralizer::from_rules(vec![
            ("bar".to_string(), "baz".to_string()),
            ("foo".to_string(), "bar".to_string()),
            ("BLASTED BACK".to_string(), "responded".to_string()),
            ("Blasted".to_string(), "opposed".to_string()),
            ("blast".to_string(), "hit".to_string()),
        ])
        .expect("valid custom rules");

        // Rules normalize case-insensitively and replacements are never rescanned: inserted
        // "bar" does not become "baz", while the original trailing " bar" does. Case style is
        // transferred per match ("BLASTED" mid-sentence stays lowercase, "Blasted Back" ->
        // "Responded").
        let input = "blast BLASTED Blasted Back foo bar";
        let result = neutralizer.neutralize(input);

        assert_eq!(result.text, "hit opposed Responded bar baz");
        assert_eq!(result.applied.len(), 5);
        assert_eq!(result.applied[1].matched, "BLASTED");
        assert_eq!(result.applied[1].replacement, "opposed");
        assert_eq!(result.applied[2].matched, "Blasted Back");
        assert_eq!(result.applied[2].replacement, "Responded");
        assert_eq!(result.applied[3].matched, "foo");
        assert_eq!(result.applied[3].replacement, "bar");
        assert_eq!(result.applied[4].matched, "bar");
        assert_eq!(result.applied[4].replacement, "baz");
        assert_trace_is_exact(input, &result);

        // Rules that differ only by ASCII case deduplicate deterministically: the last wins.
        let deduped = Neutralizer::from_rules(vec![
            ("Slammed".to_string(), "criticized".to_string()),
            ("slammed".to_string(), "hit".to_string()),
        ])
        .expect("valid duplicate-case rules");
        assert_eq!(deduped.len(), 1);
        assert_eq!(deduped.neutralize("slammed").text, "hit");
    }

    #[test]
    fn registry_errors_are_reported_cleanly() {
        assert!(matches!(
            Neutralizer::from_json_str("{"),
            Err(NeutralizerError::InvalidJson(_))
        ));
        assert!(matches!(
            Neutralizer::from_json_str(r#"{"version": 1}"#),
            Err(NeutralizerError::InvalidJson(_))
        ));
        assert_eq!(
            Neutralizer::from_rules(vec![(String::new(), "x".to_string())]).unwrap_err(),
            NeutralizerError::EmptyPattern
        );
        assert_eq!(
            NeutralizerError::EmptyPattern.to_string(),
            "neutral-verb rule pattern must not be empty"
        );

        // An empty replacements map is valid and behaves as a no-op.
        let empty = Neutralizer::from_json_str(r#"{"replacements": {}}"#).expect("empty registry");
        assert!(empty.is_empty());
        let result = empty.neutralize("slammed");
        assert_eq!(result.text, "slammed");
        assert!(result.applied.is_empty());
    }

    #[test]
    fn neutralize_result_round_trips_through_serde_json_for_audit_traces() {
        let result = registry().neutralize("BIG SHOCK; Centre slammed");
        let json = serde_json::to_string(&result).expect("serialize trace");
        let round_tripped: NeutralizeResult =
            serde_json::from_str(&json).expect("deserialize trace");

        assert_eq!(round_tripped, result);
        assert!(json.contains(r#""matched":"BIG SHOCK""#));
        assert!(json.contains(r#""replacement":"Update""#));
        assert!(json.contains(r#""byte_start":"#));
        assert!(json.contains(r#""byte_end":"#));
    }
}
