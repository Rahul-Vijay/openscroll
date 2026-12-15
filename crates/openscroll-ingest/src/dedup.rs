//! Stage 01B: 128-permutation MinHash + Banded LSH wire-copy deduplication.
//!
//! Uses 32 bands × 4 `u16` rows. Each band key is packed into a single `u64`
//! (zero heap allocation for keys) and every LSH candidate is verified with
//! exact MinHash Jaccard via [`MinHashSig::is_wire_duplicate`].

use std::collections::HashMap;

use openscroll_core::minhash::{
    DEFAULT_SHINGLE_WORDS, DEFAULT_WIRE_JACCARD_MIN, MINHASH_PERMS, MinHashSig,
};

pub const LSH_BANDS: usize = 32;
pub const LSH_ROWS: usize = 4;

const _: () = assert!(LSH_BANDS * LSH_ROWS == MINHASH_PERMS);

/// Pack one 4-row LSH band into a single `u64` key.
#[inline]
fn band_key(signature: &MinHashSig, band: usize) -> u64 {
    let base = band * LSH_ROWS;
    ((signature.hashes[base] as u64) << 48)
        | ((signature.hashes[base + 1] as u64) << 32)
        | ((signature.hashes[base + 2] as u64) << 16)
        | (signature.hashes[base + 3] as u64)
}

/// An article ready for wire-copy deduplication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireDoc {
    pub article_id: u64,
    pub source_id: String,
    pub parent_group: String,
    pub published_at: i64,
    pub signature: MinHashSig,
}

impl WireDoc {
    pub fn from_text(
        article_id: u64,
        source_id: impl Into<String>,
        parent_group: impl Into<String>,
        published_at: i64,
        text: &str,
    ) -> Self {
        Self {
            article_id,
            source_id: source_id.into(),
            parent_group: parent_group.into(),
            published_at,
            signature: MinHashSig::from_text(text, DEFAULT_SHINGLE_WORDS),
        }
    }
}

/// A syndicated copy collapsed into an earlier canonical dispatch.
#[derive(Debug, Clone, PartialEq)]
pub struct CollapsedWireCopy {
    pub article_id: u64,
    pub source_id: String,
    pub parent_group: String,
    pub published_at: i64,
    pub jaccard: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WireDedupGroup {
    pub group_id: u64,
    pub canonical: WireDoc,
    pub collapsed: Vec<CollapsedWireCopy>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DedupDecision {
    NewCanonical {
        group_id: u64,
    },
    CollapsedWireCopy {
        group_id: u64,
        canonical_article_id: u64,
        jaccard: f32,
    },
}

/// Bounded-memory LSH index for Stage 01B wire deduplication.
pub struct WireDedupIndex {
    threshold: f32,
    next_group_id: u64,
    bands: [HashMap<u64, Vec<u64>>; LSH_BANDS],
    groups: HashMap<u64, WireDedupGroup>,
    candidates_buf: Vec<u64>,
}

impl Default for WireDedupIndex {
    fn default() -> Self {
        Self::new(DEFAULT_WIRE_JACCARD_MIN)
    }
}

impl WireDedupIndex {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold,
            next_group_id: 1,
            bands: std::array::from_fn(|_| HashMap::new()),
            groups: HashMap::new(),
            candidates_buf: Vec::with_capacity(64),
        }
    }

    #[inline]
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    #[inline]
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    pub fn group(&self, group_id: u64) -> Option<&WireDedupGroup> {
        self.groups.get(&group_id)
    }

    /// Total number of group ids stored across all 32 band buckets.
    pub fn band_entry_count(&self) -> usize {
        self.bands
            .iter()
            .map(|band| band.values().map(Vec::len).sum::<usize>())
            .sum()
    }

    /// Number of distinct band keys currently retained (empty buckets are removed).
    pub fn band_bucket_count(&self) -> usize {
        self.bands.iter().map(HashMap::len).sum()
    }

    pub fn insert(&mut self, doc: WireDoc) -> DedupDecision {
        // Gather candidate group ids from all 32 packed band keys into the reusable scratch buffer.
        self.candidates_buf.clear();
        for band in 0..LSH_BANDS {
            let key = band_key(&doc.signature, band);
            if let Some(bucket) = self.bands[band].get(&key) {
                self.candidates_buf.extend_from_slice(bucket);
            }
        }
        self.candidates_buf.sort_unstable();
        self.candidates_buf.dedup();

        // Single-pass exact Jaccard verification against every LSH candidate.
        let mut best: Option<(u64, f32)> = None;
        for &group_id in &self.candidates_buf {
            let Some(group) = self.groups.get(&group_id) else {
                continue;
            };
            let jaccard = doc.signature.jaccard(&group.canonical.signature);
            if jaccard >= self.threshold && best.is_none_or(|(_, best_j)| jaccard > best_j) {
                best = Some((group_id, jaccard));
            }
        }

        if let Some((group_id, jaccard)) = best {
            let Some(group) = self.groups.get_mut(&group_id) else {
                unreachable!("candidate group id disappeared during insert");
            };
            let canonical_article_id = group.canonical.article_id;
            group.collapsed.push(CollapsedWireCopy {
                article_id: doc.article_id,
                source_id: doc.source_id,
                parent_group: doc.parent_group,
                published_at: doc.published_at,
                jaccard,
            });
            return DedupDecision::CollapsedWireCopy {
                group_id,
                canonical_article_id,
                jaccard,
            };
        }

        // New canonical dispatch: index it under all 32 packed band keys.
        let keys: [u64; LSH_BANDS] = std::array::from_fn(|band| band_key(&doc.signature, band));
        let group_id = self.next_group_id;
        self.next_group_id += 1;
        for (band, key) in keys.into_iter().enumerate() {
            self.bands[band].entry(key).or_default().push(group_id);
        }
        self.groups.insert(
            group_id,
            WireDedupGroup {
                group_id,
                canonical: doc,
                collapsed: Vec::new(),
            },
        );
        DedupDecision::NewCanonical { group_id }
    }

    /// Evict canonical groups older than `min_published_at` from the group table
    /// and from every LSH band map so memory for the 36h sliding window stays bounded.
    pub fn evict_older_than(&mut self, min_published_at: i64) -> usize {
        let stale: Vec<u64> = self
            .groups
            .iter()
            .filter(|(_, group)| group.canonical.published_at < min_published_at)
            .map(|(&group_id, _)| group_id)
            .collect();

        let mut removed = 0usize;
        for group_id in stale {
            let Some(group) = self.groups.remove(&group_id) else {
                continue;
            };
            for band in 0..LSH_BANDS {
                let key = band_key(&group.canonical.signature, band);
                let now_empty = match self.bands[band].get_mut(&key) {
                    Some(bucket) => {
                        bucket.retain(|id| *id != group_id);
                        bucket.is_empty()
                    }
                    None => false,
                };
                if now_empty {
                    self.bands[band].remove(&key);
                }
            }
            removed += 1;
        }
        removed
    }
}

/// Deduplicate a batch deterministically: earliest `(published_at, article_id)`
/// dispatch becomes canonical for each wire-copy cluster.
pub fn deduplicate_batch(docs: Vec<WireDoc>, threshold: f32) -> Vec<WireDedupGroup> {
    let mut sorted = docs;
    sorted.sort_by_key(|doc| (doc.published_at, doc.article_id));

    let mut index = WireDedupIndex::new(threshold);
    for doc in sorted {
        index.insert(doc);
    }

    let mut groups: Vec<WireDedupGroup> = index.groups.into_values().collect();
    groups.sort_by_key(|group| {
        (
            group.canonical.published_at,
            group.canonical.article_id,
            group.group_id,
        )
    });
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE_WIRE: &str = "The Reserve Bank of India Monetary Policy Committee on Monday cut the benchmark repo rate by 25 basis points to 6.00 percent, reducing floating home loan EMIs and prompting commercial banks to revise fixed deposit yields across all maturities nationwide. Governor officials noted that retail inflation remained within the four percent target band and projected steady gross domestic product growth through the next fiscal year while keeping policy stance neutral.";

    const LOCAL_REPORT: &str = "Hundreds of home buyers queued outside bank branches in Pune and Nagpur on Monday morning after lenders struggled to update floating-rate EMI schedules following the surprise repo cut. Regional bank managers told reporters that branch staff worked overtime to print revised repayment tables, while housing finance executives warned that transmission to existing borrowers could take two billing cycles across rural districts.";

    fn wire_variant(tag: &str) -> String {
        format!("{BASE_WIRE} {tag}")
    }

    #[test]
    fn collapses_five_syndicated_copies_and_keeps_local_reporting() {
        let mut index = WireDedupIndex::default();

        let canonical =
            WireDoc::from_text(9005, "ie-wire", "express-group", 1_700_000_500, BASE_WIRE);
        assert_eq!(
            index.insert(canonical.clone()),
            DedupDecision::NewCanonical { group_id: 1 }
        );

        for (i, source) in ["pti", "ani", "thehindu", "ndtv"].into_iter().enumerate() {
            let doc = WireDoc::from_text(
                9100 + i as u64,
                source,
                format!("group-{source}"),
                1_700_000_600 + i as i64,
                &wire_variant(&format!("wire bulletin {i}")),
            );
            let decision = index.insert(doc);
            match decision {
                DedupDecision::CollapsedWireCopy {
                    group_id,
                    canonical_article_id,
                    jaccard,
                } => {
                    assert_eq!(group_id, 1);
                    assert_eq!(canonical_article_id, 9005);
                    assert!(
                        jaccard >= DEFAULT_WIRE_JACCARD_MIN,
                        "expected wire duplicate, got {jaccard}"
                    );
                }
                other => panic!("expected collapsed wire copy, got {other:?}"),
            }
        }

        let local = WireDoc::from_text(
            9200,
            "punemirror",
            "local-pune",
            1_700_000_700,
            LOCAL_REPORT,
        );
        let local_decision = index.insert(local);
        assert!(
            matches!(local_decision, DedupDecision::NewCanonical { .. }),
            "local original reporting must stay separate: {local_decision:?}"
        );

        let group = index.group(1).expect("wire group exists");
        assert_eq!(group.canonical.article_id, 9005);
        assert_eq!(group.collapsed.len(), 4);
        assert_eq!(index.group_count(), 2);
        assert_eq!(index.band_entry_count(), 2 * LSH_BANDS);
    }

    #[test]
    fn batch_orders_earliest_dispatch_as_canonical() {
        let docs = vec![
            WireDoc::from_text(3, "ani", "ani-group", 300, &wire_variant("late copy")),
            WireDoc::from_text(1, "pti", "pti-group", 100, BASE_WIRE),
            WireDoc::from_text(2, "thehindu", "th-group", 200, &wire_variant("second copy")),
            WireDoc::from_text(4, "pune-local", "local", 150, LOCAL_REPORT),
        ];

        let groups = deduplicate_batch(docs, DEFAULT_WIRE_JACCARD_MIN);
        assert_eq!(groups.len(), 2);
        let wire_group = &groups[0];
        assert_eq!(wire_group.canonical.article_id, 1);
        assert_eq!(wire_group.collapsed.len(), 2);
        let mut collapsed_ids: Vec<u64> =
            wire_group.collapsed.iter().map(|c| c.article_id).collect();
        collapsed_ids.sort_unstable();
        assert_eq!(collapsed_ids, vec![2, 3]);

        let local_group = &groups[1];
        assert_eq!(local_group.canonical.article_id, 4);
        assert!(local_group.collapsed.is_empty());
    }

    #[test]
    fn lsh_agrees_with_exact_pairwise_similarity_on_synthetic_corpus() {
        // Six distinct clusters of four near-identical wire copies each.
        let cluster_subjects = [
            "Reserve Bank of India Monetary Policy Committee repo rate liquidity banks inflation deposits loans",
            "Chennai Metropolitan Water Supply Sewerage Board desalination plant pipeline reservoir monsoon supply residents",
            "Jakarta commuter rail extension station viaduct commuters ticketing contract construction opening",
            "Tamil Nadu State Transport Corporation bus fare revision diesel subsidy routes depot strike",
            "Mumbai Coastal Road tunnel girder bridge traffic diversion monsoon engineering deadline inauguration",
            "Kerala State Electricity Board tariff petition solar rooftop hydro reservoir peak demand summer",
        ];

        let mut docs = Vec::new();
        let mut article_id = 1u64;
        for (cluster_idx, subject) in cluster_subjects.iter().enumerate() {
            let base = format!(
                "{subject} officials said detailed engineering assessments and public consultations would continue through the coming fiscal quarter with independent audits published online for every district."
            );
            for variant in 0..4 {
                let text =
                    format!("{base} bulletin variant {cluster_idx}_{variant} confirmed by desk.");
                docs.push(WireDoc::from_text(
                    article_id,
                    format!("outlet-{variant}"),
                    format!("group-{variant}"),
                    1_000 + variant,
                    &text,
                ));
                article_id += 1;
            }
        }

        // Brute-force reference grouping using exact pairwise MinHash duplicate checks.
        let mut sorted = docs.clone();
        sorted.sort_by_key(|d| (d.published_at, d.article_id));
        let mut exact_canonicals: Vec<&WireDoc> = Vec::new();
        let mut exact_cluster_of: Vec<(u64, u64)> = Vec::new(); // (article_id, canonical_id)
        for doc in &sorted {
            let mut matched = None;
            for canonical in &exact_canonicals {
                if doc
                    .signature
                    .is_wire_duplicate(&canonical.signature, DEFAULT_WIRE_JACCARD_MIN)
                {
                    matched = Some(canonical.article_id);
                    break;
                }
            }
            if let Some(canonical_id) = matched {
                exact_cluster_of.push((doc.article_id, canonical_id));
            } else {
                exact_canonicals.push(doc);
                exact_cluster_of.push((doc.article_id, doc.article_id));
            }
        }

        // Same sequential insertion through the LSH index must agree 100%.
        let mut index = WireDedupIndex::default();
        let mut lsh_cluster_of: Vec<(u64, u64)> = Vec::new();
        for doc in &sorted {
            let article_id = doc.article_id;
            match index.insert(doc.clone()) {
                DedupDecision::NewCanonical { .. } => {
                    lsh_cluster_of.push((article_id, article_id));
                }
                DedupDecision::CollapsedWireCopy {
                    canonical_article_id,
                    ..
                } => {
                    lsh_cluster_of.push((article_id, canonical_article_id));
                }
            }
        }
        assert_eq!(lsh_cluster_of, exact_cluster_of);
        assert_eq!(index.group_count(), cluster_subjects.len());
        assert_eq!(index.group_count(), exact_canonicals.len());
        let total_collapsed: usize = (1..=index.group_count() as u64)
            .filter_map(|gid| index.group(gid))
            .map(|g| g.collapsed.len())
            .sum();
        assert_eq!(total_collapsed, docs.len() - cluster_subjects.len());
    }

    #[test]
    fn eviction_removes_stale_groups_and_all_band_entries() {
        let mut index = WireDedupIndex::default();
        let old = WireDoc::from_text(10, "pti", "pti-group", 1_000, BASE_WIRE);
        assert_eq!(
            index.insert(old),
            DedupDecision::NewCanonical { group_id: 1 }
        );
        let fresh = WireDoc::from_text(20, "pune-local", "local", 2_000, LOCAL_REPORT);
        assert_eq!(
            index.insert(fresh),
            DedupDecision::NewCanonical { group_id: 2 }
        );
        assert_eq!(index.group_count(), 2);
        assert_eq!(index.band_entry_count(), 2 * LSH_BANDS);

        let evicted = index.evict_older_than(1_500);
        assert_eq!(evicted, 1);
        assert_eq!(index.group_count(), 1);
        assert_eq!(index.band_entry_count(), LSH_BANDS);
        assert!(
            index.band_bucket_count() <= LSH_BANDS,
            "stale buckets should not linger"
        );
        assert!(index.group(1).is_none());
        assert!(index.group(2).is_some());

        // An old wire copy inserted after eviction is treated as new, not collapsed into freed memory.
        let stale_again = WireDoc::from_text(30, "ani", "ani-group", 1_100, BASE_WIRE);
        let decision = index.insert(stale_again);
        assert!(
            matches!(decision, DedupDecision::NewCanonical { group_id: 3 }),
            "evicted group must not be resurrected: {decision:?}"
        );
        assert_eq!(index.group_count(), 2);
        assert_eq!(index.band_entry_count(), 2 * LSH_BANDS);

        // Evicting everything cleans all band maps.
        let all = index.evict_older_than(i64::MAX);
        assert_eq!(all, 2);
        assert_eq!(index.group_count(), 0);
        assert_eq!(index.band_entry_count(), 0);
        assert_eq!(index.band_bucket_count(), 0);
    }
}
