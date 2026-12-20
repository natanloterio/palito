//! Lookup drafting (prompt lookup decoding): when the last tokens already
//! appeared earlier in the sequence, propose the tokens that followed them
//! there. It needs no weights and wins on text that repeats its context, such
//! as code edits, quotes or structured output. Verification keeps the output
//! equal to plain greedy decoding.

/// Shortest suffix that may match; shorter ones match too often and their
/// drafts were mostly rejected (mirrors Atomic `kCopyMatch = 8`).
pub(super) const MIN_NGRAM: usize = 8;
/// Longest suffix tried first; longer matches predict the continuation better.
pub(super) const MAX_NGRAM: usize = 12;
/// Draft tokens per verification when `--draft-tokens` is not given.
pub(super) const DEFAULT_TOKENS: usize = 3;

/// Up to `max` tokens that followed the most recent earlier occurrence of the
/// sequence's last `n` tokens, trying `n` from `MAX_NGRAM` down to `MIN_NGRAM`.
/// `history` holds the evaluated tokens and `last` the sampled one after them.
pub(super) fn draft(history: &[i32], last: i32, max: usize) -> Vec<i32> {
    if max == 0 {
        return Vec::new();
    }
    let len = history.len() + 1;
    let at = |i: usize| if i < history.len() { history[i] } else { last };
    for n in (MIN_NGRAM..=MAX_NGRAM.min(len - 1)).rev() {
        let suffix = len - n;
        // Most recent match first: nearby text predicts the continuation best.
        for start in (0..suffix).rev() {
            if (0..n).all(|k| at(start + k) == at(suffix + k)) {
                let from = start + n;
                let end = (from + max).min(len);
                if from < end {
                    return (from..end).map(at).collect();
                }
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::draft;

    #[test]
    fn continues_the_most_recent_repeat() {
        let history = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 2, 3, 4, 5, 6, 7, 8,
        ];
        assert_eq!(draft(&history, 9, 2), vec![11, 12]);
    }

    #[test]
    fn prefers_the_longest_match() {
        let history = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 42, 99, 2, 3, 4, 5, 6, 7, 8, 9, 11, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        assert_eq!(draft(&history, 9, 1), vec![42]);
    }

    #[test]
    fn stops_at_the_end_of_the_sequence() {
        // The latest match ends where the suffix starts: only what exists is proposed.
        let history = [3, 3, 3, 3, 3, 3, 3, 3, 3];
        assert_eq!(draft(&history, 3, 8), vec![3]);
    }

    #[test]
    fn proposes_nothing_without_a_repeat() {
        assert!(draft(&[1, 2, 3, 4, 5, 6, 7, 8], 9, 4).is_empty());
        assert!(draft(&[], 5, 4).is_empty());
        assert!(draft(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7], 8, 0).is_empty());
    }

    #[test]
    fn a_short_repeat_is_not_a_match() {
        // Only 7 tokens repeat, which is shorter than MIN_NGRAM (8).
        assert!(draft(&[1, 2, 3, 4, 5, 6, 7, 99, 1, 2, 3, 4, 5, 6], 7, 3).is_empty());
    }
}
