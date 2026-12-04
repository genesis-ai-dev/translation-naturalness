use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::char_lm::InterpolatedCharWB;
use crate::skelegram::WordSkelegramModel;
use crate::text::{char_script_id, surface_tokens, SurfaceToken};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NatSpanFlag {
    /// `"script_alien" | "repeat_loop" | "typo_repair" | "swap_calque" | "char_spike"`
    pub kind: String,
    pub token: String,
    pub token_index: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub score: f64,
    pub reason: String,
    pub suggested_fix: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NatSpanReport {
    pub engine_version: String,
    pub base_score: f64,
    pub conformal_p: f64,
    pub flags: Vec<NatSpanFlag>,
}

/// Detect contiguous repeated word spans (`X` immediately followed by `X`).
/// - `k = 1` (single word) requires >= 3 consecutive repeats (allows legitimate 2x like "Truly, truly").
/// - `k = 2..=6` requires >= 2 consecutive repeats AND phrase length >= 5 chars.
pub fn find_contiguous_loops(toks: &[SurfaceToken]) -> Vec<NatSpanFlag> {
    let n = toks.len();
    let mut out = Vec::new();
    if n < 4 {
        return out;
    }
    let mut flagged: AHashSet<usize> = AHashSet::new();
    for k in 1..=6usize {
        let mut i = 0;
        while i + 2 * k <= n {
            let matches = (0..k).all(|j| toks[i + j].folded == toks[i + k + j].folded);
            if matches {
                let mut reps = 2usize;
                while i + (reps + 1) * k <= n
                    && (0..k).all(|j| toks[i + j].folded == toks[i + reps * k + j].folded)
                {
                    reps += 1;
                }
                let ok = (k == 1 && reps >= 3) || (k >= 2 && reps >= 2);
                if ok && !flagged.contains(&(i + k)) {
                    let phrase: String = toks[(i + k)..(i + 2 * k)]
                        .iter()
                        .map(|t| t.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    if phrase.chars().count() >= 5 || k == 1 {
                        let byte_start = toks[i + k].byte_start;
                        let byte_end = toks[i + 2 * k - 1].byte_end;
                        out.push(NatSpanFlag {
                            kind: "repeat_loop".to_string(),
                            token: phrase,
                            token_index: i + k,
                            byte_start,
                            byte_end,
                            score: (reps * k) as f64,
                            reason: format!("repeated phrase ({reps}x contiguous {k}-gram)"),
                            suggested_fix: Some(String::new()),
                        });
                        for p in (i + k)..(i + 2 * k) {
                            flagged.insert(p);
                        }
                    }
                }
                i += reps * k;
            } else {
                i += 1;
            }
        }
    }
    out
}

/// Prefix- and suffix-safe interior 1-edit typo match against frequent attested corpus words.
/// Requires first AND last char to match (preventing false positives on Bantu/Semitic prefix
/// inflections or fusional/agglutinative suffix inflections!).
pub fn find_interior_typo_repair(
    word: &str,
    seen_words: &AHashMap<String, u32>,
    min_count: u32,
) -> Option<(String, u32)> {
    let chars: Vec<char> = word.chars().collect();
    let len = chars.len();
    if len < 5 || seen_words.get(word).copied().unwrap_or(0) > 0 {
        return None;
    }

    let mut best: Option<(String, u32)> = None;
    let mut cand = String::with_capacity(word.len());

    // 1. Interior adjacent transpositions: 1 <= i < len - 2 (preserves chars[0] AND chars[len-1]!)
    for i in 1..(len.saturating_sub(2)) {
        if chars[i] == chars[i + 1] {
            continue;
        }
        cand.clear();
        for &c in &chars[..i] {
            cand.push(c);
        }
        cand.push(chars[i + 1]);
        cand.push(chars[i]);
        for &c in &chars[(i + 2)..] {
            cand.push(c);
        }
        let c = seen_words.get(&cand).copied().unwrap_or(0);
        if c >= min_count && best.as_ref().is_none_or(|b| c > b.1) {
            best = Some((cand.clone(), c));
        }
    }

    // 2. Interior single-char deletion: 1 <= i < len - 1 (extra letter typed inside word; preserves ends!)
    if len >= 6 {
        let del_min = (min_count * 2).max(4);
        for i in 1..(len - 1) {
            cand.clear();
            for (j, &c) in chars.iter().enumerate() {
                if j != i {
                    cand.push(c);
                }
            }
            let c = seen_words.get(&cand).copied().unwrap_or(0);
            if c >= del_min && best.as_ref().is_none_or(|b| c > b.1) {
                best = Some((cand.clone(), c));
            }
        }
    }

    best
}

pub fn word_mean_surprisal(lm: &InterpolatedCharWB, folded_word: &str) -> f64 {
    let padded = format!(" {folded_word} ");
    let (h, _) = lm.surprisals(&padded);
    h.iter().sum::<f64>() / h.len().max(1) as f64
}

pub fn localize_naturalness_spans(
    text: &str,
    char_lm: &InterpolatedCharWB,
    word_skel: &WordSkelegramModel,
    seen_words: &AHashMap<String, u32>,
    allowed_scripts: &AHashSet<u8>,
    n_train: usize,
    word_mean_thr: f64,
    swap_gain_thr: f64,
    is_phonetic_mode: bool,
) -> Vec<NatSpanFlag> {
    let toks = surface_tokens(text);
    if toks.is_empty() {
        return Vec::new();
    }
    let mut flags: Vec<NatSpanFlag> = Vec::new();
    let mut flagged: AHashSet<usize> = AHashSet::new();

    // 1. Deterministic foreign-script leak check (orthographic mode)
    if !is_phonetic_mode && !allowed_scripts.is_empty() {
        for (idx, tok) in toks.iter().enumerate() {
            if tok.is_all_digits || tok.folded.is_empty() {
                continue;
            }
            let mut has_alien = false;
            for ch in tok.folded.chars() {
                let sid = char_script_id(ch);
                if sid != 0 && !allowed_scripts.contains(&sid) {
                    has_alien = true;
                    break;
                }
            }
            if has_alien {
                flags.push(NatSpanFlag {
                    kind: "script_alien".to_string(),
                    token: tok.text.clone(),
                    token_index: idx,
                    byte_start: tok.byte_start,
                    byte_end: tok.byte_end,
                    score: 10.0,
                    reason: "foreign script character".to_string(),
                    suggested_fix: None,
                });
                flagged.insert(idx);
            }
        }
    }

    // 2. Deterministic contiguous repeat loops
    for lp in find_contiguous_loops(&toks) {
        flagged.insert(lp.token_index);
        flags.push(lp);
    }

    if !is_phonetic_mode {
        // 3. Counterfactual interior 1-edit typo repair (prefix/suffix safe!)
        let min_vocab = if n_train < 150 {
            2
        } else if n_train < 600 {
            4
        } else {
            5
        };
        for (idx, tok) in toks.iter().enumerate() {
            if flagged.contains(&idx) || tok.is_all_digits {
                continue;
            }
            if let Some((fix, freq)) = find_interior_typo_repair(&tok.folded, seen_words, min_vocab)
            {
                let h_bad = word_mean_surprisal(char_lm, &tok.folded);
                let h_fix = word_mean_surprisal(char_lm, &fix);
                let gain = h_bad - h_fix;
                if gain >= 0.45 {
                    flags.push(NatSpanFlag {
                        kind: "typo_repair".to_string(),
                        token: tok.text.clone(),
                        token_index: idx,
                        byte_start: tok.byte_start,
                        byte_end: tok.byte_end,
                        score: gain,
                        reason: format!("likely typo (near '{fix}', corpus freq={freq})"),
                        suggested_fix: Some(fix),
                    });
                    flagged.insert(idx);
                }
            }
        }

        // 4. Conformal whole-word mean char-surprisal spike (catches extreme same-script gibberish/bleed)
        for (idx, tok) in toks.iter().enumerate() {
            if flagged.contains(&idx) || tok.is_all_digits {
                continue;
            }
            let clen = tok.folded.chars().count();
            if clen < 5 || seen_words.get(&tok.folded).copied().unwrap_or(0) >= 2 {
                continue;
            }
            let m = word_mean_surprisal(char_lm, &tok.folded);
            if m >= word_mean_thr {
                if n_train < 150 && tok.is_capitalized && idx > 0 && m < word_mean_thr + 1.0 {
                    continue;
                }
                flags.push(NatSpanFlag {
                    kind: "char_spike".to_string(),
                    token: tok.text.clone(),
                    token_index: idx,
                    byte_start: tok.byte_start,
                    byte_end: tok.byte_end,
                    score: m,
                    reason: format!("unusual spelling/phonotactics (mean surprisal {m:.2} bits)"),
                    suggested_fix: None,
                });
                flagged.insert(idx);
            }
        }

        // 5. Counterfactual adjacent-swap sPMI gain (catches word-order calques)
        let gains = word_skel.swap_gains(text);
        if let Some((best_g, bi, a, b)) = gains
            .into_iter()
            .max_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal))
        {
            if best_g >= swap_gain_thr && !flagged.contains(&bi) && bi + 1 < toks.len() {
                let phrase = format!("{} {}", toks[bi].text, toks[bi + 1].text);
                let fix = format!("{} {}", toks[bi + 1].text, toks[bi].text);
                flags.push(NatSpanFlag {
                    kind: "swap_calque".to_string(),
                    token: phrase,
                    token_index: bi,
                    byte_start: toks[bi].byte_start,
                    byte_end: toks[bi + 1].byte_end,
                    score: best_g,
                    reason: format!("unusual word order (swapping '{a} {b}' -> '{b} {a}' improves sPMI by +{best_g:.2})"),
                    suggested_fix: Some(fix),
                });
            }
        }
    }

    flags
}
