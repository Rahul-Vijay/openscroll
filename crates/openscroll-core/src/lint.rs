//! Stage 03 deterministic verification helpers:
//! 1. 100% numeric fidelity lint (every digit token in summary must exist in sources)
//! 2. Loaded-verb neutralizer pass

use std::collections::HashSet;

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
pub fn check_word_budget(summary: &str, min_words: usize, max_words: usize) -> Result<usize, usize> {
    let count = summary.split_whitespace().count();
    if count >= min_words && count <= max_words {
        Ok(count)
    } else {
        Err(count)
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
        let hallucinated = "Personal UPI transfers will face a 2% charge above ₹5,000 starting next month.";

        assert!(verify_numeric_fidelity(good, &sources).is_ok());
        let err = verify_numeric_fidelity(hallucinated, &sources).unwrap_err();
        assert_eq!(err, vec!["2", "5000"]);
    }
}
