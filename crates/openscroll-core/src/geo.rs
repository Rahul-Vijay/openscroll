//! Multilingual India/SEA geo-alias normalization backed by a `daachorse`
//! double-array Aho-Corasick automaton.
//!
//! Matching is ASCII case-insensitive, leftmost-longest, and enforces Unicode/Indic word
//! boundaries via [`is_word_char`], which treats combining marks as word characters while
//! excluding Indic punctuation (danda, double danda), currency symbols, and ASCII punctuation.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

use daachorse::{CharwiseDoubleArrayAhoCorasick, CharwiseDoubleArrayAhoCorasickBuilder, MatchKind};
use serde::{Deserialize, Serialize};

/// Returns `true` when `ch` is part of a word for alias boundary purposes.
///
/// Rust's `char::is_alphanumeric()` is `false` for Unicode combining marks, which would
/// otherwise allow a match to end or begin in the middle of an Indic/SEA grapheme cluster.
/// This helper adds combining marks from Latin and Indic/SEA scripts while deliberately
/// excluding Indic punctuation such as Devanagari danda (`।` U+0964) and double danda
/// (`॥` U+0965), Thai baht (`฿` U+0E3F), currency symbols such as `₹` (U+20B9), and all
/// ASCII punctuation.
#[inline]
pub fn is_word_char(ch: char) -> bool {
    if ch.is_alphanumeric() {
        return true;
    }
    let cp = ch as u32;
    matches!(
        cp,
        // Latin combining diacritical marks
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20F0
            | 0xFE20..=0xFE2F
            // Devanagari combining marks (excludes danda U+0964 and double danda U+0965)
            | 0x0900..=0x0903
            | 0x093A..=0x093C
            | 0x093E..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            // Bengali
            | 0x0981..=0x0983
            | 0x09BC
            | 0x09BE..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            // Gurmukhi
            | 0x0A01..=0x0A03
            | 0x0A3C
            | 0x0A3E..=0x0A4D
            | 0x0A51
            | 0x0A70..=0x0A71
            | 0x0A75
            // Gujarati
            | 0x0A81..=0x0A83
            | 0x0ABC
            | 0x0ABE..=0x0ACD
            | 0x0AE2..=0x0AE3
            // Odia
            | 0x0B01..=0x0B03
            | 0x0B3C
            | 0x0B3E..=0x0B4D
            | 0x0B55..=0x0B57
            | 0x0B62..=0x0B63
            // Tamil
            | 0x0B82
            | 0x0BBE..=0x0BCD
            | 0x0BD7
            // Telugu
            | 0x0C00..=0x0C04
            | 0x0C3E..=0x0C4D
            | 0x0C55..=0x0C56
            | 0x0C62..=0x0C63
            // Kannada
            | 0x0C81..=0x0C83
            | 0x0CBC
            | 0x0CBE..=0x0CCD
            | 0x0CD5..=0x0CD6
            | 0x0CE2..=0x0CE3
            // Malayalam
            | 0x0D00..=0x0D03
            | 0x0D3B..=0x0D3C
            | 0x0D3E..=0x0D4D
            | 0x0D57
            | 0x0D62..=0x0D63
            // Sinhala
            | 0x0D81..=0x0D83
            | 0x0DCA
            | 0x0DCF..=0x0DDF
            | 0x0DF2..=0x0DF3
            // Tibetan
            | 0x0F18..=0x0F19
            | 0x0F35
            | 0x0F37
            | 0x0F39
            | 0x0F3E..=0x0F3F
            | 0x0F71..=0x0F84
            | 0x0F86..=0x0F87
            // Thai combining marks (excludes baht U+0E3F and punctuation)
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            // Lao
            | 0x0EB1
            | 0x0EB4..=0x0EBC
            | 0x0EC8..=0x0ECD
            // Myanmar
            | 0x102B..=0x103E
            | 0x1056..=0x1059
            | 0x105E..=0x1060
            | 0x1062..=0x1064
            | 0x1067..=0x106D
            | 0x1071..=0x1074
            | 0x1082..=0x108D
            | 0x108F
            | 0x109A..=0x109D
            // Khmer
            | 0x17B6..=0x17D3
            | 0x17DD
    )
}

/// ASCII-only lowercase folding. Each input scalar maps to exactly one output scalar of the
/// same UTF-8 byte width, so byte offsets into the folded string equal byte offsets into the
/// original. Borrows `input` without allocating when it contains no ASCII uppercase bytes.
#[inline]
pub(crate) fn fold_ascii_lowercase(input: &str) -> Cow<'_, str> {
    if !input.bytes().any(|b| b.is_ascii_uppercase()) {
        return Cow::Borrowed(input);
    }
    Cow::Owned(input.chars().map(|ch| ch.to_ascii_lowercase()).collect())
}

/// Returns the byte index immediately after the scalar starting at `index` (a char boundary).
#[inline]
pub(crate) fn next_char_boundary(text: &str, index: usize) -> usize {
    index + text[index..].chars().next().map_or(1, char::len_utf8)
}

/// Errors returned while constructing a [`GeoNormalizer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeoError {
    /// The registry JSON was malformed or missing required fields.
    InvalidJson(String),
    /// The registry declares `version: 0`, which is not supported.
    UnsupportedVersion(u32),
    /// A region code was empty or whitespace-only.
    EmptyRegionCode,
    /// A region had an empty or whitespace-only display name.
    EmptyDisplayName { region: String },
    /// A region had no aliases, or one of its aliases was empty/whitespace-only.
    EmptyAlias { region: String },
    /// A region's `bit_index` was not in `0..64`.
    BitIndexOutOfRange { region: String, bit_index: u8 },
    /// Two regions declared the same `bit_index`.
    DuplicateBitIndex {
        bit_index: u8,
        first: String,
        second: String,
    },
    /// A region referenced a parent code that does not exist in the registry.
    MissingParent { region: String, parent: String },
    /// The parent hierarchy contains a cycle.
    ParentCycle { region: String },
    /// The same normalized alias was mapped to two different regions.
    ConflictingAlias {
        alias: String,
        first: String,
        second: String,
    },
    /// The underlying double-array Aho-Corasick automaton rejected the alias set.
    Automaton(String),
}

impl fmt::Display for GeoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(message) => write!(f, "invalid geo-alias registry JSON: {message}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported geo-alias registry version: {version}")
            }
            Self::EmptyRegionCode => f.write_str("geo region code must not be empty"),
            Self::EmptyDisplayName { region } => {
                write!(f, "geo region '{region}' display_name must not be empty")
            }
            Self::EmptyAlias { region } => {
                write!(f, "geo region '{region}' must have non-empty aliases")
            }
            Self::BitIndexOutOfRange { region, bit_index } => write!(
                f,
                "geo region '{region}' bit_index {bit_index} must be less than 64"
            ),
            Self::DuplicateBitIndex {
                bit_index,
                first,
                second,
            } => write!(
                f,
                "geo regions '{first}' and '{second}' share bit_index {bit_index}"
            ),
            Self::MissingParent { region, parent } => write!(
                f,
                "geo region '{region}' references missing parent '{parent}'"
            ),
            Self::ParentCycle { region } => {
                write!(
                    f,
                    "geo region hierarchy contains a parent cycle at '{region}'"
                )
            }
            Self::ConflictingAlias {
                alias,
                first,
                second,
            } => write!(
                f,
                "geo alias '{alias}' conflicts between regions '{first}' and '{second}'"
            ),
            Self::Automaton(message) => {
                write!(f, "failed to build geo-alias automaton: {message}")
            }
        }
    }
}

impl std::error::Error for GeoError {}

/// One geographic alias occurrence recorded against exact UTF-8 byte offsets in the input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeoMention {
    /// Exact original slice `input[byte_start..byte_end]`.
    pub matched: String,
    /// Canonical region code from the registry (for example `IN-KA-BLR`).
    pub canonical_region: String,
    /// Human-readable region display name.
    pub display_name: String,
    /// Bit position assigned to this canonical region in `geo_mask`.
    pub bit_index: u8,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Result of extracting geographic aliases from a single text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeoExtraction {
    pub mentions: Vec<GeoMention>,
    /// Deduplicated canonical regions actually matched, sorted ascending.
    pub region_ids: Vec<String>,
    /// Bitwise OR of the full ancestor masks of every matched region.
    pub geo_mask: u64,
    /// Deepest matched region, tie-broken by mention frequency descending, then code ascending.
    pub primary_region: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeoRegistryJson {
    version: u32,
    regions: BTreeMap<String, GeoRegionJson>,
}

#[derive(Debug, Deserialize)]
struct GeoRegionJson {
    bit_index: u8,
    #[serde(default)]
    parent: Option<String>,
    display_name: String,
    aliases: Vec<String>,
}

#[derive(Debug, Clone)]
struct GeoRegion {
    code: String,
    bit_index: u8,
    display_name: String,
    depth: usize,
    ancestor_mask: u64,
}

#[derive(Debug, Clone)]
struct GeoAliasRule {
    /// ASCII-lowercased alias used for case-insensitive matching.
    pattern: String,
    region_idx: usize,
    /// Number of Unicode scalar values in `pattern` (longest-match priority key).
    char_len: usize,
    /// Index of the longest other rule whose `pattern` is a strict prefix of this one.
    shorter_prefix: Option<usize>,
}

/// Deterministic multilingual geographic alias normalizer backed by a double-array
/// Aho-Corasick automaton (`daachorse`).
#[derive(Clone)]
pub struct GeoNormalizer {
    automaton: CharwiseDoubleArrayAhoCorasick<usize>,
    /// Alias rules sorted by descending char length, then lexicographically.
    rules: Vec<GeoAliasRule>,
    /// Canonical regions sorted by region code.
    regions: Vec<GeoRegion>,
    region_index: BTreeMap<String, usize>,
}

impl fmt::Debug for GeoNormalizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeoNormalizer")
            .field("regions", &self.regions.len())
            .field("aliases", &self.rules.len())
            .finish_non_exhaustive()
    }
}

impl GeoNormalizer {
    /// Parses the public `registries/geo_aliases.json` payload and builds a normalizer.
    pub fn from_json_str(json: &str) -> Result<Self, GeoError> {
        let registry: GeoRegistryJson =
            serde_json::from_str(json).map_err(|err| GeoError::InvalidJson(err.to_string()))?;
        if registry.version == 0 {
            return Err(GeoError::UnsupportedVersion(0));
        }

        let mut regions: Vec<GeoRegion> = Vec::with_capacity(registry.regions.len());
        let mut region_index: BTreeMap<String, usize> = BTreeMap::new();
        let mut parents: Vec<Option<String>> = Vec::with_capacity(registry.regions.len());
        let mut bit_owners: [Option<usize>; 64] = [None; 64];
        let mut alias_owner: BTreeMap<String, String> = BTreeMap::new();
        let mut raw_rules: Vec<(String, usize)> = Vec::new();

        for (code, def) in registry.regions {
            if code.trim().is_empty() {
                return Err(GeoError::EmptyRegionCode);
            }
            if def.display_name.trim().is_empty() {
                return Err(GeoError::EmptyDisplayName { region: code });
            }
            if def.aliases.is_empty() || def.aliases.iter().any(|alias| alias.trim().is_empty()) {
                return Err(GeoError::EmptyAlias { region: code });
            }
            if def.bit_index >= 64 {
                return Err(GeoError::BitIndexOutOfRange {
                    region: code,
                    bit_index: def.bit_index,
                });
            }
            if let Some(owner) = bit_owners[def.bit_index as usize] {
                return Err(GeoError::DuplicateBitIndex {
                    bit_index: def.bit_index,
                    first: regions[owner].code.clone(),
                    second: code,
                });
            }

            let idx = regions.len();
            bit_owners[def.bit_index as usize] = Some(idx);
            region_index.insert(code.clone(), idx);
            regions.push(GeoRegion {
                code: code.clone(),
                bit_index: def.bit_index,
                display_name: def.display_name,
                depth: 0,
                ancestor_mask: 0,
            });
            parents.push(def.parent);

            for alias in def.aliases {
                let folded = fold_ascii_lowercase(&alias).into_owned();
                if let Some(existing) = alias_owner.get(&folded) {
                    if existing != &code {
                        return Err(GeoError::ConflictingAlias {
                            alias: folded,
                            first: existing.clone(),
                            second: code,
                        });
                    }
                    continue;
                }
                alias_owner.insert(folded.clone(), code.clone());
                raw_rules.push((folded, idx));
            }
        }

        let mut parent_indices: Vec<Option<usize>> = Vec::with_capacity(regions.len());
        for (idx, parent) in parents.iter().enumerate() {
            let Some(parent_code) = parent else {
                parent_indices.push(None);
                continue;
            };
            let Some(&parent_idx) = region_index.get(parent_code) else {
                return Err(GeoError::MissingParent {
                    region: regions[idx].code.clone(),
                    parent: parent_code.clone(),
                });
            };
            parent_indices.push(Some(parent_idx));
        }

        // Resolve hierarchy depth and full ancestor bitmask (self OR all parent bits) in one
        // iterative pass per root path. State 0 = unvisited, 1 = on current path, 2 = resolved.
        let count = regions.len();
        let mut depth = vec![0usize; count];
        let mut ancestor_mask = vec![0u64; count];
        let mut state = vec![0u8; count];
        let mut path: Vec<usize> = Vec::with_capacity(count);
        for start in 0..count {
            if state[start] == 2 {
                continue;
            }
            path.clear();
            let mut cur = start;
            while state[cur] == 0 {
                state[cur] = 1;
                path.push(cur);
                match parent_indices[cur] {
                    Some(parent) => cur = parent,
                    None => break,
                }
            }
            // A cycle exists only if the walk closed on a node that itself has a parent. A
            // parentless root legitimately ends the walk in state 1 before being resolved below.
            if state[cur] == 1 && parent_indices[cur].is_some() {
                return Err(GeoError::ParentCycle {
                    region: regions[cur].code.clone(),
                });
            }
            for &node in path.iter().rev() {
                let own_bit = 1u64 << regions[node].bit_index;
                match parent_indices[node] {
                    Some(parent) => {
                        depth[node] = depth[parent] + 1;
                        ancestor_mask[node] = own_bit | ancestor_mask[parent];
                    }
                    None => {
                        depth[node] = 0;
                        ancestor_mask[node] = own_bit;
                    }
                }
                state[node] = 2;
            }
        }
        for idx in 0..count {
            regions[idx].depth = depth[idx];
            regions[idx].ancestor_mask = ancestor_mask[idx];
        }

        let mut rules: Vec<GeoAliasRule> = raw_rules
            .into_iter()
            .map(|(pattern, region_idx)| GeoAliasRule {
                char_len: pattern.chars().count(),
                pattern,
                region_idx,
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
                .map_err(|err| GeoError::Automaton(err.to_string()))?;

        Ok(Self {
            automaton,
            rules,
            regions,
            region_index,
        })
    }

    /// Returns the number of canonical regions loaded.
    #[inline]
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    /// Returns `true` when no canonical regions are loaded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Returns the full ancestor bitmask (own bit OR every parent bit) for `canonical_region`.
    #[inline]
    pub fn region_mask(&self, canonical_region: &str) -> Option<u64> {
        self.region_index
            .get(canonical_region)
            .map(|&idx| self.regions[idx].ancestor_mask)
    }

    /// Returns the single-bit mask (`1u64 << bit_index`) for `canonical_region` without
    /// parent ancestor bits. Use this for Zoom-Stack block routing and `UserProfileBin`
    /// emergency-pin masks against ancestor-propagated story `geo_mask` values so national
    /// stories do not leak into hyperlocal city/state blocks.
    #[inline]
    pub fn region_bit(&self, canonical_region: &str) -> Option<u64> {
        self.region_index
            .get(canonical_region)
            .map(|&idx| 1u64 << self.regions[idx].bit_index)
    }

    /// Scans `text` left-to-right and invokes `on_match(rule_idx, byte_start, byte_end)` for
    /// every boundary-valid, non-overlapping alias match.
    fn scan_matches<F>(&self, text: &str, mut on_match: F)
    where
        F: FnMut(usize, usize, usize),
    {
        if self.rules.is_empty() || text.is_empty() {
            return;
        }
        let folded = fold_ascii_lowercase(text);
        debug_assert_eq!(folded.len(), text.len());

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
                    on_match(idx, start, end);
                    search_from = end;
                }
                None => {
                    search_from = next_char_boundary(text, start);
                }
            }
        }
    }

    /// Extracts every geographic alias mention with exact UTF-8 byte offsets, the deduplicated
    /// canonical region list, the hierarchy-propagated `geo_mask`, and the primary region.
    pub fn extract(&self, text: &str) -> GeoExtraction {
        let mut mentions: Vec<GeoMention> = Vec::new();
        let mut counts: BTreeMap<usize, usize> = BTreeMap::new();

        self.scan_matches(text, |rule_idx, start, end| {
            let region = &self.regions[self.rules[rule_idx].region_idx];
            mentions.push(GeoMention {
                matched: text[start..end].to_string(),
                canonical_region: region.code.clone(),
                display_name: region.display_name.clone(),
                bit_index: region.bit_index,
                byte_start: start,
                byte_end: end,
            });
            *counts.entry(self.rules[rule_idx].region_idx).or_insert(0) += 1;
        });

        let mut geo_mask = 0u64;
        let mut region_ids = Vec::with_capacity(counts.len());
        for &idx in counts.keys() {
            geo_mask |= self.regions[idx].ancestor_mask;
            region_ids.push(self.regions[idx].code.clone());
        }
        region_ids.sort();

        // Most specific (deepest) region wins; ties break by mention frequency descending, then
        // canonical code ascending.
        let mut primary_idx: Option<usize> = None;
        for (&idx, &count) in &counts {
            let region = &self.regions[idx];
            let replace = match primary_idx {
                None => true,
                Some(current_idx) => {
                    let current = &self.regions[current_idx];
                    let current_count = counts[&current_idx];
                    region.depth > current.depth
                        || (region.depth == current.depth
                            && (count > current_count
                                || (count == current_count && region.code < current.code)))
                }
            };
            if replace {
                primary_idx = Some(idx);
            }
        }
        let primary_region = primary_idx.map(|idx| self.regions[idx].code.clone());

        GeoExtraction {
            mentions,
            region_ids,
            geo_mask,
            primary_region,
        }
    }

    /// Replaces every boundary-valid alias match in `text` with its canonical `display_name` in
    /// a single pass. Returns `Cow::Borrowed(text)` with no output allocation when no matched
    /// alias differs from its canonical display name.
    pub fn canonicalize_text<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let mut output: Option<String> = None;
        let mut copied_until = 0usize;

        self.scan_matches(text, |rule_idx, start, end| {
            let display_name = &self.regions[self.rules[rule_idx].region_idx].display_name;
            if &text[start..end] == display_name {
                return;
            }
            let out = output.get_or_insert_with(|| String::with_capacity(text.len()));
            out.push_str(&text[copied_until..start]);
            out.push_str(display_name);
            copied_until = end;
        });

        match output {
            Some(mut out) => {
                out.push_str(&text[copied_until..]);
                Cow::Owned(out)
            }
            None => Cow::Borrowed(text),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const REGISTRY_JSON: &str = include_str!("../../../registries/geo_aliases.json");

    fn normalizer() -> GeoNormalizer {
        GeoNormalizer::from_json_str(REGISTRY_JSON).expect("public geo registry must load")
    }

    fn assert_mentions_slice_exactly(input: &str, extraction: &GeoExtraction) {
        for mention in &extraction.mentions {
            assert!(mention.byte_start < mention.byte_end);
            assert!(mention.byte_end <= input.len());
            assert!(input.is_char_boundary(mention.byte_start));
            assert!(input.is_char_boundary(mention.byte_end));
            assert_eq!(
                &input[mention.byte_start..mention.byte_end],
                mention.matched
            );
        }
    }

    #[test]
    fn loads_public_registry_and_exposes_region_masks() {
        let geo = normalizer();
        assert_eq!(geo.len(), 26);
        assert!(!geo.is_empty());
        assert_eq!(geo.region_mask("WORLD"), Some(1 << 0));
        assert_eq!(
            geo.region_mask("IN-KA-BLR"),
            Some((1 << 3) | (1 << 2) | (1 << 1))
        );
        assert_eq!(
            geo.region_mask("SEA-MY-SBH"),
            Some((1 << 20) | (1 << 18) | (1 << 16))
        );
        assert_eq!(geo.region_mask("UNKNOWN"), None);
    }

    #[test]
    fn region_bit_isolates_hyperlocal_blocks_while_rolling_up_to_ancestors() {
        let geo = normalizer();
        let assam_bit = geo.region_bit("IN-AS").expect("IN-AS");
        let blr_bit = geo.region_bit("IN-KA-BLR").expect("IN-KA-BLR");
        let india_bit = geo.region_bit("IN").expect("IN");
        let sea_bit = geo.region_bit("SEA").expect("SEA");
        let world_bit = geo.region_bit("WORLD").expect("WORLD");
        let bits = [assam_bit, blr_bit, india_bit, sea_bit, world_bit];
        for (i, &bit) in bits.iter().enumerate() {
            assert_eq!(bit.count_ones(), 1);
            for (j, &other) in bits.iter().enumerate() {
                if i != j {
                    assert_eq!(bit & other, 0);
                }
            }
        }

        let assam_mask = geo.region_mask("IN-AS").expect("IN-AS mask");
        assert_ne!(assam_mask & assam_bit, 0);
        assert_ne!(assam_mask & india_bit, 0);
        // `WORLD` is a sibling root in registries/geo_aliases.json rather than an ancestor of
        // `IN`, so rolling up to `IN` does not set the `WORLD` bit.
        assert_eq!(assam_mask & world_bit, 0);
        assert_eq!(assam_mask & blr_bit, 0);
        assert_eq!(assam_mask & sea_bit, 0);

        let india_mask = geo.region_mask("IN").expect("IN mask");
        assert_ne!(india_mask & india_bit, 0);
        assert_eq!(india_mask & assam_bit, 0);
        assert_eq!(india_mask & blr_bit, 0);

        assert_eq!(geo.region_bit("UNKNOWN"), None);
    }

    #[test]
    fn extracts_multilingual_mentions_with_exact_utf8_byte_offsets() {
        let geo = normalizer();
        let input = "बेंगलुरु। ಬೆಂಗಳೂರು, சென்னை, தமிழ்நாடு — ₹500; Hà Nội; กรุงเทพมหานคร; 新加坡";
        let extraction = geo.extract(input);

        assert_eq!(extraction.mentions.len(), 7);
        assert_mentions_slice_exactly(input, &extraction);
        assert_eq!(extraction.mentions[0].matched, "बेंगलुरु");
        assert_eq!(extraction.mentions[0].canonical_region, "IN-KA-BLR");
        assert_eq!(extraction.mentions[1].matched, "ಬೆಂಗಳೂರು");
        assert_eq!(extraction.mentions[1].canonical_region, "IN-KA-BLR");
        assert_eq!(extraction.mentions[2].matched, "சென்னை");
        assert_eq!(extraction.mentions[2].canonical_region, "IN-TN-MAA");
        assert_eq!(extraction.mentions[3].matched, "தமிழ்நாடு");
        assert_eq!(extraction.mentions[3].canonical_region, "IN-TN");
        assert_eq!(extraction.mentions[4].matched, "Hà Nội");
        assert_eq!(extraction.mentions[4].canonical_region, "SEA-VN");
        assert_eq!(extraction.mentions[5].matched, "กรุงเทพมหานคร");
        assert_eq!(extraction.mentions[5].canonical_region, "SEA-TH");
        assert_eq!(extraction.mentions[6].matched, "新加坡");
        assert_eq!(extraction.mentions[6].canonical_region, "SEA-SG");

        let delhi = input.find("बेंगलुरु").expect("Devanagari needle");
        assert_eq!(extraction.mentions[0].byte_start, delhi);
        assert_eq!(extraction.mentions[0].byte_end, delhi + "बेंगलुरु".len());
        // `₹` and the ASCII digits around it are untouched.
        assert_eq!(extraction.mentions[0].bit_index, 3);

        assert_eq!(
            extraction.region_ids,
            vec![
                "IN-KA-BLR",
                "IN-TN",
                "IN-TN-MAA",
                "SEA-SG",
                "SEA-TH",
                "SEA-VN"
            ]
        );
        assert_eq!(extraction.primary_region.as_deref(), Some("IN-KA-BLR"));
        let expected_mask = (1 << 3)
            | (1 << 2)
            | (1 << 1)
            | (1 << 8)
            | (1 << 9)
            | (1 << 17)
            | (1 << 16)
            | (1 << 23)
            | (1 << 24);
        assert_eq!(extraction.geo_mask, expected_mask);
    }

    #[test]
    fn is_word_char_treats_combining_marks_as_word_and_excludes_punctuation_and_currency() {
        assert!(is_word_char('ा')); // Devanagari vowel sign AA U+093E
        assert!(is_word_char('्')); // Devanagari virama U+094D
        assert!(is_word_char('ु')); // Devanagari vowel sign U U+0941
        assert!(is_word_char('\u{0CC6}')); // Kannada vowel sign E
        assert!(is_word_char('\u{0BBF}')); // Tamil vowel sign I
        assert!(is_word_char('\u{0D4D}')); // Malayalam virama
        assert!(is_word_char('\u{0E31}')); // Thai mai han akat
        assert!(is_word_char('\u{0301}')); // Latin combining acute
        assert!(is_word_char('A'));
        assert!(is_word_char('ಬ'));

        assert!(!is_word_char('।')); // danda
        assert!(!is_word_char('॥')); // double danda
        assert!(!is_word_char('₹'));
        assert!(!is_word_char('฿'));
        assert!(!is_word_char('.'));
        assert!(!is_word_char(','));
        assert!(!is_word_char('-'));
        assert!(!is_word_char(' '));
    }

    #[test]
    fn indic_combining_mark_boundaries_reject_midword_and_accept_punctuation() {
        let geo = normalizer();

        let danda = geo.extract("बेंगलुरु।");
        assert_eq!(danda.mentions.len(), 1);
        assert_eq!(danda.mentions[0].matched, "बेंगलुरु");
        assert_eq!(danda.mentions[0].canonical_region, "IN-KA-BLR");

        // Glued to a following Indic consonant/matra sequence: must not match mid-word.
        for glued in [
            "बेंगलुरुवासी",
            "बेंगलुरुके",
            "ಬೆಂಗಳೂರುನಲ್ಲಿ",
            "சென்னைக்கு",
            "Bangalorean",
            "Mumbaikar",
        ] {
            let extraction = geo.extract(glued);
            assert!(
                extraction.mentions.is_empty(),
                "expected no match in {glued:?}, got {:?}",
                extraction.mentions
            );
            assert_eq!(extraction.region_ids, Vec::<String>::new());
            assert_eq!(extraction.geo_mask, 0);
            assert_eq!(extraction.primary_region, None);
        }

        for delimited in [
            "ಬೆಂಗಳೂರು,",
            "சென்னை.",
            "(Chennai)",
            "Bangalore!",
            "Mumbai—local",
            "\"Singapore\"",
        ] {
            let extraction = geo.extract(delimited);
            assert_eq!(
                extraction.mentions.len(),
                1,
                "expected one match in {delimited:?}"
            );
        }
    }

    #[test]
    fn ancestor_mask_propagates_hierarchy_without_unrelated_roots() {
        let geo = normalizer();

        let blr = geo.extract("Bengaluru");
        assert_eq!(blr.region_ids, vec!["IN-KA-BLR"]);
        assert_eq!(blr.geo_mask, (1 << 3) | (1 << 2) | (1 << 1));
        assert_eq!(blr.geo_mask & (1 << 0), 0, "WORLD must not be set");
        assert_eq!(blr.geo_mask & (1 << 16), 0, "SEA must not be set");

        let bom = geo.extract("Bombay");
        assert_eq!(bom.geo_mask, (1 << 5) | (1 << 4) | (1 << 1));
        assert_eq!(bom.primary_region.as_deref(), Some("IN-MH-BOM"));

        let sg = geo.extract("Singapura");
        assert_eq!(sg.geo_mask, (1 << 17) | (1 << 16));
        assert_eq!(sg.geo_mask & (1 << 1), 0, "IN must not be set");

        let kl = geo.extract("Trivandrum");
        assert_eq!(kl.geo_mask, (1 << 10) | (1 << 1));
        assert_eq!(kl.primary_region.as_deref(), Some("IN-KL"));

        let world = geo.extract("World");
        assert_eq!(world.geo_mask, 1);
        assert_eq!(world.primary_region.as_deref(), Some("WORLD"));
    }

    #[test]
    fn primary_region_prefers_depth_then_frequency_then_canonical_code() {
        let geo = normalizer();

        // Deeper city beats shallower state regardless of encounter order.
        let deeper = geo.extract("Karnataka and Bengaluru");
        assert_eq!(deeper.primary_region.as_deref(), Some("IN-KA-BLR"));
        assert_eq!(deeper.region_ids, vec!["IN-KA", "IN-KA-BLR"]);

        // Same depth, same frequency: lexicographically smaller canonical code wins.
        let code_tie = geo.extract("Pune and Mumbai");
        assert_eq!(code_tie.primary_region.as_deref(), Some("IN-MH-BOM"));

        // Same depth: higher mention frequency wins.
        let freq_tie = geo.extract("Mumbai, Pune and Pune again");
        assert_eq!(freq_tie.primary_region.as_deref(), Some("IN-MH-PNQ"));

        let empty = geo.extract("");
        assert!(empty.mentions.is_empty());
        assert!(empty.region_ids.is_empty());
        assert_eq!(empty.geo_mask, 0);
        assert_eq!(empty.primary_region, None);
    }

    #[test]
    fn canonicalize_text_uses_borrowed_zero_output_alloc_fast_path() {
        let geo = normalizer();

        let clean = "Parliament passed the finance bill after a lengthy debate.";
        let unchanged = geo.canonicalize_text(clean);
        assert!(matches!(unchanged, Cow::Borrowed(_)));
        assert_eq!(unchanged, clean);

        // A matched alias already equal to its canonical display name still borrows the input.
        let exact = "Bengaluru";
        let exact_out = geo.canonicalize_text(exact);
        assert!(matches!(exact_out, Cow::Borrowed(_)));
        assert_eq!(exact_out, exact);

        let bangalore = geo.canonicalize_text("Bangalore");
        assert!(matches!(bangalore, Cow::Owned(_)));
        assert_eq!(bangalore, "Bengaluru");

        let mixed = geo.canonicalize_text("New Delhi and Bombay");
        assert_eq!(mixed, "Delhi and Mumbai");

        let indic = geo.canonicalize_text("बेंगलुरु।");
        assert_eq!(indic, "Bengaluru।");

        let multi = geo.canonicalize_text("Hà Nội; กรุงเทพมหานคร; 新加坡");
        assert_eq!(multi, "Vietnam; Thailand; Singapore");

        // Inserted canonical names are never rescanned.
        let single_pass = geo.canonicalize_text("Bombay Bangalore");
        assert_eq!(single_pass, "Mumbai Bengaluru");
    }

    #[test]
    fn strict_prefix_fallback_uses_shorter_boundary_valid_alias() {
        let json = json!({
            "version": 1,
            "regions": {
                "LONG": {
                    "bit_index": 0,
                    "parent": null,
                    "display_name": "Long Place",
                    "aliases": ["New Delhi", "New"]
                }
            }
        })
        .to_string();
        let geo = GeoNormalizer::from_json_str(&json).expect("custom registry");
        // Both aliases belong to the same region; "New Delhiites" rejects the longer match due to
        // the trailing word char, then falls back to "New" which ends at a space boundary.
        let extraction = geo.extract("New Delhiites");
        assert_eq!(extraction.mentions.len(), 1);
        assert_eq!(extraction.mentions[0].matched, "New");
        assert_eq!(
            geo.canonicalize_text("New Delhiites"),
            "Long Place Delhiites"
        );
        assert_eq!(geo.canonicalize_text("New Delhi"), "Long Place");
    }

    #[test]
    fn rejects_invalid_registries() {
        assert!(matches!(
            GeoNormalizer::from_json_str("{"),
            Err(GeoError::InvalidJson(_))
        ));

        let version_zero = json!({"version": 0, "regions": {}}).to_string();
        assert_eq!(
            GeoNormalizer::from_json_str(&version_zero).unwrap_err(),
            GeoError::UnsupportedVersion(0)
        );

        let bit_range = json!({
            "version": 1,
            "regions": {
                "A": {"bit_index": 64, "parent": null, "display_name": "A", "aliases": ["Alpha"]}
            }
        })
        .to_string();
        assert!(matches!(
            GeoNormalizer::from_json_str(&bit_range),
            Err(GeoError::BitIndexOutOfRange { bit_index: 64, .. })
        ));

        let duplicate_bit = json!({
            "version": 1,
            "regions": {
                "A": {"bit_index": 1, "parent": null, "display_name": "A", "aliases": ["Alpha"]},
                "B": {"bit_index": 1, "parent": null, "display_name": "B", "aliases": ["Beta"]}
            }
        })
        .to_string();
        assert!(matches!(
            GeoNormalizer::from_json_str(&duplicate_bit),
            Err(GeoError::DuplicateBitIndex { bit_index: 1, .. })
        ));

        let missing_parent = json!({
            "version": 1,
            "regions": {
                "A": {"bit_index": 1, "parent": "NOPE", "display_name": "A", "aliases": ["Alpha"]}
            }
        })
        .to_string();
        assert!(matches!(
            GeoNormalizer::from_json_str(&missing_parent),
            Err(GeoError::MissingParent { .. })
        ));

        let cycle = json!({
            "version": 1,
            "regions": {
                "A": {"bit_index": 1, "parent": "B", "display_name": "A", "aliases": ["Alpha"]},
                "B": {"bit_index": 2, "parent": "A", "display_name": "B", "aliases": ["Beta"]}
            }
        })
        .to_string();
        assert!(matches!(
            GeoNormalizer::from_json_str(&cycle),
            Err(GeoError::ParentCycle { .. })
        ));

        let self_cycle = json!({
            "version": 1,
            "regions": {
                "A": {"bit_index": 1, "parent": "A", "display_name": "A", "aliases": ["Alpha"]}
            }
        })
        .to_string();
        assert!(matches!(
            GeoNormalizer::from_json_str(&self_cycle),
            Err(GeoError::ParentCycle { .. })
        ));

        let empty_code = json!({
            "version": 1,
            "regions": {
                " ": {"bit_index": 0, "parent": null, "display_name": "A", "aliases": ["Alpha"]}
            }
        })
        .to_string();
        assert_eq!(
            GeoNormalizer::from_json_str(&empty_code).unwrap_err(),
            GeoError::EmptyRegionCode
        );

        let empty_display = json!({
            "version": 1,
            "regions": {
                "A": {"bit_index": 0, "parent": null, "display_name": " ", "aliases": ["Alpha"]}
            }
        })
        .to_string();
        assert!(matches!(
            GeoNormalizer::from_json_str(&empty_display),
            Err(GeoError::EmptyDisplayName { .. })
        ));

        let empty_alias = json!({
            "version": 1,
            "regions": {
                "A": {"bit_index": 0, "parent": null, "display_name": "A", "aliases": [" "]}
            }
        })
        .to_string();
        assert!(matches!(
            GeoNormalizer::from_json_str(&empty_alias),
            Err(GeoError::EmptyAlias { .. })
        ));

        let no_aliases = json!({
            "version": 1,
            "regions": {
                "A": {"bit_index": 0, "parent": null, "display_name": "A", "aliases": []}
            }
        })
        .to_string();
        assert!(matches!(
            GeoNormalizer::from_json_str(&no_aliases),
            Err(GeoError::EmptyAlias { .. })
        ));

        let conflicting = json!({
            "version": 1,
            "regions": {
                "A": {"bit_index": 1, "parent": null, "display_name": "A", "aliases": ["Pune"]},
                "B": {"bit_index": 2, "parent": null, "display_name": "B", "aliases": ["pune"]}
            }
        })
        .to_string();
        assert!(matches!(
            GeoNormalizer::from_json_str(&conflicting),
            Err(GeoError::ConflictingAlias { .. })
        ));

        let err = GeoNormalizer::from_json_str(&version_zero).unwrap_err();
        assert!(err.to_string().contains("version: 0"));
        let _: &dyn std::error::Error = &err;
    }

    #[test]
    fn extraction_result_round_trips_through_serde_json() {
        let geo = normalizer();
        let extraction = geo.extract("Bengaluru and Singapore");
        let json = serde_json::to_string(&extraction).expect("serialize extraction");
        let round_tripped: GeoExtraction =
            serde_json::from_str(&json).expect("deserialize extraction");
        assert_eq!(round_tripped, extraction);
    }
}
