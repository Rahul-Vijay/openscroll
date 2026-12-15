//! Bare-metal SIMD vector math and quantization primitives for Stage 01
//! multilingual clustering (1024-d BGE-M3 embeddings) and Stage 05 `u8` pairwise
//! similarity matrices.
//!
//! `simsimd::SpatialSimilarity::cosine` returns cosine *distance* (`1.0 - cos_sim`),
//! so every helper here carefully converts distance back to similarity and clamps it
//! to `[-1.0, 1.0]`.

use simsimd::SpatialSimilarity;

/// Normalizes `vec` to unit L2 length in place.
///
/// Returns `false` and leaves `vec` untouched when the vector is empty, contains any
/// non-finite component, or has a zero norm.
pub fn l2_normalize_in_place(vec: &mut [f32]) -> bool {
    if vec.is_empty() {
        return false;
    }
    let mut norm_sq = 0.0_f64;
    for &value in vec.iter() {
        if !value.is_finite() {
            return false;
        }
        let widened = f64::from(value);
        norm_sq += widened * widened;
    }
    if norm_sq <= 0.0 || !norm_sq.is_finite() {
        return false;
    }
    let inverse_norm = 1.0 / norm_sq.sqrt();
    if !inverse_norm.is_finite() {
        return false;
    }
    for value in vec.iter_mut() {
        *value = (f64::from(*value) * inverse_norm) as f32;
    }
    true
}

/// Returns a copy of `vec` normalized to unit L2 length, or an unchanged copy when
/// the vector cannot be normalized (zero norm, non-finite component, or empty).
pub fn l2_normalized(vec: &[f32]) -> Vec<f32> {
    let mut normalized = vec.to_vec();
    l2_normalize_in_place(&mut normalized);
    normalized
}

/// Computes the cosine similarity in `[-1.0, 1.0]` using `simsimd`.
///
/// Returns `0.0` for empty, mismatched-length, zero-norm, or non-finite vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    // Auto-vectorizable bitwise finiteness check + O(1) short-circuit zero check.
    // Needed because `simsimd`'s NEON/AVX fast-math kernels can return distance 0.0 for `(0, 0)` or `Inf`.
    if a.iter().all(|&v| v == 0.0)
        || b.iter().all(|&v| v == 0.0)
        || !a.iter().all(|v| v.is_finite())
        || !b.iter().all(|v| v.is_finite())
    {
        return 0.0;
    }
    let Some(distance) = f32::cosine(a, b) else {
        return 0.0;
    };
    let similarity = 1.0 - distance as f32;
    if !similarity.is_finite() {
        return 0.0;
    }
    similarity.clamp(-1.0, 1.0)
}

/// Symmetric per-vector `i8` quantization with one shared `f32` scale.
///
/// Uses `scale = max_abs / 127.0`, `q_i = round(v_i / scale).clamp(-127, 127) as i8`.
/// This cuts embedding memory 4x versus `f32` while keeping cosine fidelity high.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedI8Vec {
    pub values: Vec<i8>,
    pub scale: f32,
}

impl QuantizedI8Vec {
    /// Quantizes an `f32` vector symmetrically into `i8` with one max-abs scale.
    ///
    /// Empty, all-zero, or non-finite-only inputs produce an all-zero vector with
    /// `scale = 0.0`.
    pub fn from_f32(input: &[f32]) -> Self {
        let mut max_abs = 0.0_f32;
        for &value in input {
            if value.is_finite() {
                let magnitude = value.abs();
                if magnitude > max_abs {
                    max_abs = magnitude;
                }
            }
        }
        if input.is_empty() || max_abs == 0.0 || !max_abs.is_finite() {
            return Self {
                values: vec![0; input.len()],
                scale: 0.0,
            };
        }
        let scale = max_abs / 127.0;
        let values = input
            .iter()
            .map(|&value| {
                if value.is_finite() {
                    (value / scale).round().clamp(-127.0, 127.0) as i8
                } else {
                    0
                }
            })
            .collect();
        Self { values, scale }
    }

    /// Dequantizes back into `f32` values (`q_i * scale`).
    pub fn dequantize(&self) -> Vec<f32> {
        self.values
            .iter()
            .map(|&quantized| f32::from(quantized) * self.scale)
            .collect()
    }

    /// Computes cosine similarity between two quantized vectors via `simsimd` `i8`
    /// kernels. Scale cancels in the cosine ratio, so only the quantized values feed
    /// the SIMD kernel. Returns `0.0` on empty/mismatched/zero vectors.
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        if self.values.is_empty() || self.values.len() != other.values.len() {
            return 0.0;
        }
        if !self.scale.is_finite()
            || self.scale <= 0.0
            || !other.scale.is_finite()
            || other.scale <= 0.0
        {
            return 0.0;
        }
        let Some(distance) = i8::cosine(&self.values, &other.values) else {
            return 0.0;
        };
        let similarity = 1.0 - distance as f32;
        if !similarity.is_finite() {
            return 0.0;
        }
        similarity.clamp(-1.0, 1.0)
    }
}

/// Packed 1-bit sign-quantized embedding (`bit i = 1` iff `v_i >= 0.0`).
///
/// For 1024-d BGE-M3 vectors this is 16 `u64` words = 128 bytes, a 32x reduction
/// versus `f32`. [`Self::to_bytes`] emits little-endian packed bytes in the same
/// layout expected by `usearch` `ScalarKind::B1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryVec {
    pub words: Vec<u64>,
    pub dims: usize,
}

impl BinaryVec {
    /// Quantizes an `f32` vector to its sign bit vector.
    pub fn from_f32(input: &[f32]) -> Self {
        let dims = input.len();
        let mut words = vec![0_u64; dims.div_ceil(64)];
        for (index, &value) in input.iter().enumerate() {
            if value >= 0.0 {
                words[index / 64] |= 1_u64 << (index % 64);
            }
        }
        Self { words, dims }
    }

    /// Returns packed little-endian bytes (`ceil(dims / 8)` bytes), compatible with
    /// `usearch` 1-bit binary vectors.
    pub fn to_bytes(&self) -> Vec<u8> {
        let byte_len = self.dims.div_ceil(8);
        let mut bytes = vec![0_u8; byte_len];
        for (word_index, &word) in self.words.iter().enumerate() {
            let base = word_index * 8;
            if base >= byte_len {
                break;
            }
            let encoded = word.to_le_bytes();
            let take = (byte_len - base).min(8);
            bytes[base..base + take].copy_from_slice(&encoded[..take]);
        }
        bytes
    }

    /// Computes exact Hamming distance with an XOR + POPCNT loop and zero heap
    /// allocation. Mismatched dimensions return `u32::MAX`.
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        if self.dims != other.dims || self.words.len() != other.words.len() {
            return u32::MAX;
        }
        let mut distance = 0_u32;
        for (&left, &right) in self.words.iter().zip(&other.words) {
            distance = distance.saturating_add((left ^ right).count_ones());
        }
        distance
    }

    /// Computes normalized Hamming similarity in `[0.0, 1.0]` (`1 - distance / dims`).
    pub fn hamming_similarity(&self, other: &Self) -> f32 {
        if self.dims == 0 || self.dims != other.dims || self.words.len() != other.words.len() {
            return 0.0;
        }
        let distance = self.hamming_distance(other);
        let similarity = 1.0 - (distance as f32 / self.dims as f32);
        similarity.clamp(0.0, 1.0)
    }
}

/// Updates a unit-length cluster centroid incrementally when adding one new article
/// vector: `centroid = normalize((prev_count * centroid + new_vec) / (prev_count + 1))`.
///
/// Returns `false` on mismatched lengths, non-finite input, or a degenerate zero-norm
/// update (leaving the centroid unchanged in the non-finite case).
pub fn update_centroid_running(
    centroid: &mut [f32],
    prev_count: usize,
    new_vec: &[f32],
) -> bool {
    if centroid.is_empty() || centroid.len() != new_vec.len() {
        return false;
    }
    if centroid.iter().any(|v| !v.is_finite()) || new_vec.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let previous_weight = prev_count as f64;
    let total_weight = previous_weight + 1.0;
    for (current, &incoming) in centroid.iter_mut().zip(new_vec) {
        let blended = (f64::from(*current) * previous_weight + f64::from(incoming)) / total_weight;
        *current = blended as f32;
    }
    l2_normalize_in_place(centroid)
}

/// Builds a flat `n * n` row-major `u8` pairwise cosine similarity matrix
/// (`(cos.clamp(0, 1) * 255).round() as u8`, diagonal forced to `255`) ready for
/// `HotPlaneSnapshot::sim_u8` / `BlockHotPlane::sim_u8`.
pub fn pairwise_sim_u8(vectors: &[&[f32]]) -> Vec<u8> {
    let count = vectors.len();
    if count == 0 {
        return Vec::new();
    }
    let mut matrix = vec![0_u8; count * count];
    for (i, &left) in vectors.iter().enumerate() {
        matrix[i * count + i] = 255;
        for (j, &right) in vectors.iter().enumerate().skip(i + 1) {
            let similarity = cosine_similarity(left, right).clamp(0.0, 1.0);
            let quantized = (similarity * 255.0).round() as u8;
            matrix[i * count + j] = quantized;
            matrix[j * count + i] = quantized;
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0_f64;
        let mut norm_a = 0.0_f64;
        let mut norm_b = 0.0_f64;
        for (&x, &y) in a.iter().zip(b) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            norm_a += xf * xf;
            norm_b += yf * yf;
        }
        dot / (norm_a.sqrt() * norm_b.sqrt())
    }

    fn pseudo_random_vector(dims: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(dims);
        for _ in 0..dims {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Map the top 24 bits into [-1.0, 1.0].
            let unit = ((state >> 40) as f32) / ((1_u32 << 24) as f32);
            out.push(unit * 2.0 - 1.0);
        }
        out
    }

    fn approximate_norm(vec: &[f32]) -> f32 {
        vec.iter().map(|v| v * v).sum::<f32>().sqrt()
    }

    #[test]
    fn l2_normalize_scales_to_unit_and_rejects_degenerate_inputs() {
        let mut vec = vec![3.0, 4.0];
        assert!(l2_normalize_in_place(&mut vec));
        assert!((vec[0] - 0.6).abs() < 1e-6);
        assert!((vec[1] - 0.8).abs() < 1e-6);
        assert!((approximate_norm(&vec) - 1.0).abs() < 1e-6);

        let normalized = l2_normalized(&[0.0, 5.0, 0.0]);
        assert_eq!(normalized, vec![0.0, 1.0, 0.0]);

        let mut zeros = vec![0.0, 0.0, 0.0];
        assert!(!l2_normalize_in_place(&mut zeros));
        assert_eq!(zeros, vec![0.0, 0.0, 0.0]);

        let mut non_finite = vec![1.0, f32::NAN, 2.0];
        assert!(!l2_normalize_in_place(&mut non_finite));
        assert_eq!(non_finite[0], 1.0);
        assert!(non_finite[1].is_nan());
        assert_eq!(non_finite[2], 2.0);

        let mut empty: Vec<f32> = Vec::new();
        assert!(!l2_normalize_in_place(&mut empty));
    }

    #[test]
    fn cosine_similarity_matches_f64_reference_across_1024d_cases() {
        let random_a = pseudo_random_vector(1024, 1);
        let random_b = pseudo_random_vector(1024, 2);

        let cases: Vec<(Vec<f32>, Vec<f32>, f64)> = vec![
            (random_a.clone(), random_a.clone(), 1.0),
            (random_a.clone(), random_b.clone(), reference_cosine(&random_a, &random_b)),
            (
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0],
                0.0,
            ),
            (vec![1.0, -2.0, 3.0], vec![-1.0, 2.0, -3.0], -1.0),
            (vec![2.0, 4.0, 6.0], vec![1.0, 2.0, 3.0], 1.0),
        ];

        for (a, b, expected) in cases {
            let got = cosine_similarity(&a, &b);
            assert!(
                (f64::from(got) - expected).abs() < 1e-5,
                "got {got}, expected {expected}"
            );
            assert!((-1.0..=1.0).contains(&got));
        }

        // Zero, empty, mismatched, and non-finite vectors are safely zero.
        assert_eq!(cosine_similarity(&[0.0; 8], &[1.0; 8]), 0.0);
        assert_eq!(cosine_similarity(&[0.0; 8], &[0.0; 8]), 0.0);
        assert_eq!(cosine_similarity(&[], &[]), 0.0);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);
        assert_eq!(cosine_similarity(&[f32::NAN, 1.0], &[1.0, 1.0]), 0.0);
        assert_eq!(cosine_similarity(&[f32::INFINITY], &[1.0]), 0.0);
        assert_eq!(cosine_similarity(&[f32::INFINITY, 0.0], &[0.0, 1.0]), 0.0);
    }

    #[test]
    fn quantized_i8_preserves_cosine_accuracy_on_1024d_vectors() {
        let a = pseudo_random_vector(1024, 11);
        let b = pseudo_random_vector(1024, 22);
        let negative_b: Vec<f32> = b.iter().map(|v| -v).collect();

        let qa = QuantizedI8Vec::from_f32(&a);
        let qb = QuantizedI8Vec::from_f32(&b);
        let qneg = QuantizedI8Vec::from_f32(&negative_b);

        assert_eq!(qa.values.len(), 1024);
        assert!(qa.scale > 0.0);
        assert!((qa.cosine_similarity(&qa) - 1.0).abs() < 0.005);

        let f32_sim = cosine_similarity(&a, &b);
        let i8_sim = qa.cosine_similarity(&qb);
        assert!(
            (i8_sim - f32_sim).abs() < 0.02,
            "i8 {i8_sim} vs f32 {f32_sim}"
        );

        let f32_neg = cosine_similarity(&a, &negative_b);
        let i8_neg = qa.cosine_similarity(&qneg);
        assert!(
            (i8_neg - f32_neg).abs() < 0.02,
            "i8 {i8_neg} vs f32 {f32_neg}"
        );

        let dequantized = qa.dequantize();
        assert_eq!(dequantized.len(), 1024);
        for (original, restored) in a.iter().zip(&dequantized) {
            assert!((original - restored).abs() <= qa.scale * 0.5 + 1e-6);
        }

        let zeros = QuantizedI8Vec::from_f32(&[0.0; 16]);
        assert_eq!(zeros.scale, 0.0);
        assert_eq!(zeros.values, vec![0_i8; 16]);
        assert_eq!(zeros.cosine_similarity(&zeros), 0.0);
        assert_eq!(qa.cosine_similarity(&zeros), 0.0);
        assert_eq!(qa.cosine_similarity(&QuantizedI8Vec::from_f32(&a[..8])), 0.0);
    }

    #[test]
    fn binary_vec_packs_1024d_into_128_bytes_and_hamming_is_exact() {
        let mut positive = vec![1.0_f32; 1024];
        positive[0] = -1.0;
        positive[1] = 0.0; // zero counts as positive under `>= 0.0`.
        let mut almost_same = positive.clone();
        almost_same[0] = 1.0;
        almost_same[1] = -1.0;

        let a = BinaryVec::from_f32(&positive);
        let b = BinaryVec::from_f32(&almost_same);

        assert_eq!(a.dims, 1024);
        assert_eq!(a.words.len(), 16);
        assert_eq!(a.words.len() * std::mem::size_of::<u64>(), 128);
        assert_eq!(a.to_bytes().len(), 128);

        // Byte 0 has bit 0 clear (negative), bit 1 set (zero), bits 2..=7 set.
        let bytes = a.to_bytes();
        assert_eq!(bytes[0], 0b1111_1110);
        assert_eq!(bytes[1], 0b1111_1111);
        assert_eq!(bytes[127], 0b1111_1111);

        // Only positions 0 and 1 differ between the two vectors.
        assert_eq!(a.hamming_distance(&b), 2);
        assert!((a.hamming_similarity(&b) - (1.0 - 2.0 / 1024.0)).abs() < 1e-6);
        assert_eq!(a.hamming_distance(&a), 0);
        assert_eq!(a.hamming_similarity(&a), 1.0);

        let flipped_values: Vec<f32> = positive
            .iter()
            .map(|&v| if v >= 0.0 { -1.0 } else { 1.0 })
            .collect();
        let flipped = BinaryVec::from_f32(&flipped_values);
        assert_eq!(a.hamming_distance(&flipped), 1024);
        assert_eq!(a.hamming_similarity(&flipped), 0.0);

        // Non-multiple-of-64 dimensions truncate to ceil(dims / 8) bytes.
        let small = BinaryVec::from_f32(&[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
        assert_eq!(small.dims, 10);
        assert_eq!(small.words.len(), 1);
        assert_eq!(small.to_bytes().len(), 2);
        assert_eq!(small.to_bytes()[0], 0b0101_0101);
        assert_eq!(small.to_bytes()[1], 0b0000_0001);

        assert_eq!(a.hamming_distance(&small), u32::MAX);
        assert_eq!(a.hamming_similarity(&small), 0.0);
    }

    #[test]
    fn running_centroid_update_stays_unit_length_and_tracks_weighted_average() {
        let mut centroid = l2_normalized(&[1.0, 0.0, 0.0]);
        assert!((approximate_norm(&centroid) - 1.0).abs() < 1e-6);

        assert!(update_centroid_running(&mut centroid, 1, &[1.0, 1.0, 0.0]));
        assert!((approximate_norm(&centroid) - 1.0).abs() < 1e-6);
        // Raw weighted average (1*[1,0,0] + [1,1,0]) / 2 = [1, 0.5, 0].
        let expected = l2_normalized(&[1.0, 0.5, 0.0]);
        for (got, want) in centroid.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6);
        }

        assert!(update_centroid_running(&mut centroid, 2, &[0.0, 0.0, 1.0]));
        assert!((approximate_norm(&centroid) - 1.0).abs() < 1e-6);

        // Many updates must remain unit length.
        for step in 1..=500_u64 {
            let incoming = pseudo_random_vector(3, step + 77);
            assert!(update_centroid_running(
                &mut centroid,
                step as usize,
                &incoming
            ));
            assert!((approximate_norm(&centroid) - 1.0).abs() < 1e-4);
        }

        let before = centroid.clone();
        assert!(!update_centroid_running(&mut centroid, 10, &[1.0, 2.0]));
        assert_eq!(centroid, before);
        assert!(!update_centroid_running(&mut [], 0, &[]));
        assert!(!update_centroid_running(
            &mut [0.0, 0.0],
            0,
            &[0.0, 0.0]
        ));
    }

    #[test]
    fn pairwise_sim_u8_matrix_is_symmetric_and_diagonal_is_255() {
        let a = l2_normalized(&[1.0, 0.0]);
        let b = l2_normalized(&[0.0, 1.0]);
        let c = l2_normalized(&[-1.0, 0.0]);
        let vectors: Vec<&[f32]> = vec![&a, &b, &c];
        let matrix = pairwise_sim_u8(&vectors);

        assert_eq!(matrix.len(), 9);
        assert_eq!(matrix[0], 255);
        assert_eq!(matrix[4], 255);
        assert_eq!(matrix[8], 255);
        assert_eq!(matrix[1], 0); // orthogonal
        assert_eq!(matrix[2], 0); // opposite clamps to 0 similarity
        assert_eq!(matrix[3], matrix[1]);
        assert_eq!(matrix[6], matrix[2]);
        assert_eq!(matrix[5], matrix[7]);

        // Identical directions quantize to 255 off-diagonal too.
        let same = pairwise_sim_u8(&[&a, &a]);
        assert_eq!(same, vec![255, 255, 255, 255]);

        // Zero vectors still have diagonal 255 and zero off-diagonal.
        let zero = vec![0.0_f32; 4];
        let other = vec![1.0_f32, 0.0, 0.0, 0.0];
        let zero_matrix = pairwise_sim_u8(&[&zero, &other]);
        assert_eq!(zero_matrix[0], 255);
        assert_eq!(zero_matrix[3], 255);
        assert_eq!(zero_matrix[1], 0);
        assert_eq!(zero_matrix[2], 0);

        assert!(pairwise_sim_u8(&[]).is_empty());
        assert_eq!(pairwise_sim_u8(&[&a]), vec![255]);
    }
}
