//! Stage 01B: 128-permutation b-bit MinHash (256 bytes = 4 cache lines) for
//! fast syndicated wire-copy deduplication (PTI, ANI, Reuters, AP).

use xxhash_rust::xxh3::xxh3_128;

pub const MINHASH_PERMS: usize = 128;
pub const DEFAULT_SHINGLE_WORDS: usize = 5;
pub const DEFAULT_WIRE_JACCARD_MIN: f32 = 0.72;

/// Compact 256-byte b-bit MinHash signature aligned to a 64-byte CPU cache line.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinHashSig {
    pub hashes: [u16; MINHASH_PERMS],
}

impl MinHashSig {
    /// Compute a 128-permutation MinHash signature from UTF-8 text using
    /// Kirsch-Mitzenmacher double hashing (`h_i = h1 + i * h2`) over `k`-word shingles.
    pub fn from_text(text: &str, shingle_words: usize) -> Self {
        let mut mins = [u64::MAX; MINHASH_PERMS];
        let words: Vec<String> = text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_lowercase())
            .collect();

        let k = shingle_words.max(1);
        let mut buf = String::with_capacity(96);

        if words.len() < k {
            if !words.is_empty() {
                buf.push_str(&words.join(" "));
                Self::update_shingle(&mut mins, buf.as_bytes());
            }
        } else {
            for win in words.windows(k) {
                buf.clear();
                for (i, w) in win.iter().enumerate() {
                    if i > 0 {
                        buf.push(' ');
                    }
                    buf.push_str(w);
                }
                Self::update_shingle(&mut mins, buf.as_bytes());
            }
        }

        let mut hashes = [0u16; MINHASH_PERMS];
        for (dst, &m) in hashes.iter_mut().zip(mins.iter()) {
            // Use the low 16 bits of the minimum u64 (uniformly distributed, unlike biased high bits).
            *dst = (m & 0xFFFF) as u16;
        }
        Self { hashes }
    }

    #[inline]
    fn update_shingle(mins: &mut [u64; MINHASH_PERMS], bytes: &[u8]) {
        let h128 = xxh3_128(bytes);
        let h1 = h128 as u64;
        let h2 = ((h128 >> 64) as u64) | 1; // ensure odd stride
        let mut acc = h1;
        for slot in mins.iter_mut() {
            if acc < *slot {
                *slot = acc;
            }
            acc = acc.wrapping_add(h2);
        }
    }

    /// Estimate Jaccard similarity between two 256-byte signatures.
    #[inline]
    pub fn jaccard(&self, other: &Self) -> f32 {
        let mut matches = 0u32;
        for i in 0..MINHASH_PERMS {
            matches += u32::from(self.hashes[i] == other.hashes[i]);
        }
        matches as f32 / MINHASH_PERMS as f32
    }

    /// Returns `true` if two articles are likely syndicated copies of the same wire dispatch.
    #[inline]
    pub fn is_wire_duplicate(&self, other: &Self, threshold: f32) -> bool {
        self.jaccard(other) >= threshold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapses_syndicated_pti_copy_and_keeps_original_local_reporting() {
        let wire_a = "Bengaluru Metro Rail Corporation Limited announced that train services on the Purple Line between Baiyappanahalli and Whitefield were temporarily suspended for 45 minutes on Monday morning due to a signaling fault near Indiranagar station. Officials confirmed that technical crews isolated the affected track circuit and restored normal headway across all 37 stations by 9:25 AM. Commuters holding smart cards were offered free bus transfers during the outage window, according to the press dispatch.";
        let wire_b = "Bengaluru Metro Rail Corporation Limited said train services on the Purple Line between Baiyappanahalli and Whitefield were temporarily suspended for 45 minutes on Monday morning due to a signaling fault near Indiranagar station. Officials confirmed that technical crews isolated the affected track circuit and restored normal headway across all 37 stations by 9:25 AM. Commuters holding smart cards were offered free bus transfers during the outage window, according to the official release.";
        let local_orig = "Commuters queued outside Indiranagar and Halasuru stations at 8:40 AM after an axle-counter failure triggered emergency braking. BMRCL operations chief told reporters backup BMTC feeder buses were deployed across six stations by 9:05 AM while office-goers along Old Madras Road switched to autos and cabs.";

        let sig_a = MinHashSig::from_text(wire_a, DEFAULT_SHINGLE_WORDS);
        let sig_b = MinHashSig::from_text(wire_b, DEFAULT_SHINGLE_WORDS);
        let sig_c = MinHashSig::from_text(local_orig, DEFAULT_SHINGLE_WORDS);

        assert!(sig_a.is_wire_duplicate(&sig_b, DEFAULT_WIRE_JACCARD_MIN));
        assert!(!sig_a.is_wire_duplicate(&sig_c, DEFAULT_WIRE_JACCARD_MIN));
    }
}
