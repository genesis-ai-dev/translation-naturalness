use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::text::tokenize_words;

const BOS_ID: u32 = 0;
const EOS_ID: u32 = 1;

#[inline]
fn pack2(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | (b as u64)
}

#[inline]
fn pack3(a: u32, b: u32, c: u32) -> u64 {
    // Skeleton vocabulary is tiny (< 2^20), safe to pack 21 bits each.
    ((a as u64) << 42) | ((b as u64) << 21) | (c as u64)
}

/// Weighted Word Skip-Grams ("Skelegrams") with Bayesian-shrunk C-score (sPMI),
/// dispersion weighting, tail-risk aggregation, and counterfactual swap-gain diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordSkelegramModel {
    pub max_gap: usize,
    pub alpha: f64,
    pub vocab: AHashMap<String, u32>,
    /// Index `d - 1` holds counts for gap `d` (1..=max_gap).
    pub pair_counts: Vec<AHashMap<u64, u32>>,
    pub left_counts: Vec<Vec<u32>>,
    pub right_counts: Vec<Vec<u32>>,
    pub totals: Vec<u64>,
    pub word_disp: Vec<f64>,
    pub word_tf: Vec<u32>,
}

impl WordSkelegramModel {
    pub fn fit(texts: &[String], max_gap: usize, alpha: f64) -> Self {
        let max_gap = max_gap.clamp(1, 4);
        let mut vocab: AHashMap<String, u32> = AHashMap::new();
        vocab.insert("<BOS>".to_string(), BOS_ID);
        vocab.insert("<EOS>".to_string(), EOS_ID);

        let mut token_seqs: Vec<Vec<u32>> = Vec::with_capacity(texts.len());
        let mut word_tf: Vec<u32> = vec![0, 0];
        let mut word_df: Vec<u32> = vec![0, 0];
        let mut n_docs: u32 = 0;

        for t in texts {
            let toks = tokenize_words(t);
            if toks.is_empty() {
                continue;
            }
            n_docs += 1;
            let mut ids = Vec::with_capacity(toks.len() + 2);
            ids.push(BOS_ID);
            let mut seen_doc: AHashSet<u32> = AHashSet::new();
            for w in toks {
                let id = if let Some(&existing) = vocab.get(&w) {
                    existing
                } else {
                    let next = vocab.len() as u32;
                    vocab.insert(w, next);
                    word_tf.push(0);
                    word_df.push(0);
                    next
                };
                word_tf[id as usize] += 1;
                if seen_doc.insert(id) {
                    word_df[id as usize] += 1;
                }
                ids.push(id);
            }
            ids.push(EOS_ID);
            token_seqs.push(ids);
        }

        let v_len = vocab.len();
        let mut pair_counts: Vec<AHashMap<u64, u32>> = vec![AHashMap::new(); max_gap];
        let mut left_counts: Vec<Vec<u32>> = vec![vec![0u32; v_len]; max_gap];
        let mut right_counts: Vec<Vec<u32>> = vec![vec![0u32; v_len]; max_gap];
        let mut totals: Vec<u64> = vec![0; max_gap];

        for seq in &token_seqs {
            let l = seq.len();
            for d in 1..=max_gap {
                if l <= d {
                    continue;
                }
                let gi = d - 1;
                let pc = &mut pair_counts[gi];
                let lc = &mut left_counts[gi];
                let rc = &mut right_counts[gi];
                for i in 0..(l - d) {
                    let u = seq[i];
                    let v = seq[i + d];
                    *pc.entry(pack2(u, v)).or_insert(0) += 1;
                    lc[u as usize] += 1;
                    rc[v as usize] += 1;
                    totals[gi] += 1;
                }
            }
        }

        let mut word_disp = vec![0.0; v_len];
        word_disp[BOS_ID as usize] = 1.0;
        word_disp[EOS_ID as usize] = 1.0;
        if n_docs > 0 {
            for id in 2..v_len {
                let df = word_df[id] as f64;
                let tf = word_tf[id] as f64;
                if df > 0.0 {
                    let burst = (tf / df).max(1.0);
                    word_disp[id] = (1.0 + df).ln() / burst.sqrt();
                }
            }
        }

        Self {
            max_gap,
            alpha,
            vocab,
            pair_counts,
            left_counts,
            right_counts,
            totals,
            word_disp,
            word_tf,
        }
    }

    #[inline]
    pub fn word_count(&self, folded_word: &str) -> u32 {
        self.vocab
            .get(folded_word)
            .map(|&id| self.word_tf[id as usize])
            .unwrap_or(0)
    }

    #[inline]
    fn pair_spmi(&self, d_idx: usize, u: Option<u32>, v: Option<u32>) -> (f64, f64) {
        let tot = self.totals[d_idx];
        if tot == 0 {
            return (0.0, 0.0);
        }
        let (Some(uid), Some(vid)) = (u, v) else {
            return (0.0, 0.0);
        };
        let c = self.pair_counts[d_idx]
            .get(&pack2(uid, vid))
            .copied()
            .unwrap_or(0) as f64;
        let exp = (self.left_counts[d_idx][uid as usize] as f64
            * self.right_counts[d_idx][vid as usize] as f64)
            / tot as f64;
        let spmi = ((c + self.alpha) / (exp + self.alpha)).log2();
        (spmi, exp)
    }

    /// Returns `(spmi_mean, disp_spmi_mean, tail_spmi)` in one single pass.
    pub fn score_all(&self, text: &str) -> (f64, f64, f64) {
        let toks = tokenize_words(text);
        if toks.is_empty() {
            return (-10.0, -10.0, -10.0);
        }
        let mut seq: Vec<Option<u32>> = Vec::with_capacity(toks.len() + 2);
        seq.push(Some(BOS_ID));
        for w in &toks {
            seq.push(self.vocab.get(w).copied());
        }
        seq.push(Some(EOS_ID));

        let l = seq.len();
        let mut spmi_num = 0.0;
        let mut spmi_den = 0.0;
        let mut disp_num = 0.0;
        let mut disp_den = 0.0;
        let mut weighted_vals: Vec<f64> = Vec::with_capacity(l * self.max_gap);

        for d in 1..=self.max_gap {
            let gi = d - 1;
            if self.totals[gi] == 0 || l <= d {
                continue;
            }
            let wd = 1.0 / d as f64;
            for i in 0..(l - d) {
                let u = seq[i];
                let v = seq[i + d];
                let (spmi, _) = self.pair_spmi(gi, u, v);
                spmi_num += wd * spmi;
                spmi_den += wd;
                weighted_vals.push(wd * spmi);

                let du = u.map(|id| self.word_disp[id as usize]).unwrap_or(0.0);
                let dv = v.map(|id| self.word_disp[id as usize]).unwrap_or(0.0);
                let aw = wd * (0.25 + 0.5 * (du + dv));
                disp_num += aw * spmi;
                disp_den += aw;
            }
        }

        let spmi_mean = spmi_num / spmi_den.max(1e-9);
        let disp_mean = disp_num / disp_den.max(1e-9);
        let tail_spmi = if weighted_vals.is_empty() {
            0.0
        } else {
            weighted_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let k = (weighted_vals.len() / 4).clamp(1, 3).min(weighted_vals.len());
            let worst_tail = weighted_vals[..k].iter().sum::<f64>() / k as f64;
            let mean_v = weighted_vals.iter().sum::<f64>() / weighted_vals.len() as f64;
            0.5 * mean_v + 0.5 * worst_tail.min(0.0)
        };

        (spmi_mean, disp_mean, tail_spmi)
    }

    fn local_spmi(&self, seq: &[Option<u32>], center_lo: usize, center_hi: usize) -> f64 {
        let l = seq.len();
        let mut tot_s = 0.0;
        let max_d = self.max_gap.min(2);
        for d in 1..=max_d {
            let gi = d - 1;
            if self.totals[gi] == 0 {
                continue;
            }
            let wd = 1.0 / d as f64;
            let i_start = center_lo.saturating_sub(d);
            let i_end = (center_hi + 1).min(l.saturating_sub(d));
            for i in i_start..i_end {
                let j = i + d;
                if j < center_lo || i > center_hi {
                    continue;
                }
                let (spmi, _) = self.pair_spmi(gi, seq[i], seq[j]);
                tot_s += wd * spmi;
            }
        }
        tot_s
    }

    /// Counterfactual adjacent-swap local sPMI gain for every adjacent token pair `(i, i+1)`.
    /// Returns `Vec<(gain, token_idx_0based, left_word, right_word)>`.
    pub fn swap_gains(&self, text: &str) -> Vec<(f64, usize, String, String)> {
        let toks = tokenize_words(text);
        if toks.len() < 4 {
            return Vec::new();
        }
        let mut seq: Vec<Option<u32>> = Vec::with_capacity(toks.len() + 2);
        seq.push(Some(BOS_ID));
        for w in &toks {
            seq.push(self.vocab.get(w).copied());
        }
        seq.push(Some(EOS_ID));

        let mut gains = Vec::with_capacity(toks.len().saturating_sub(1));
        for i in 1..(seq.len() - 2) {
            let a = &toks[i - 1];
            let b = &toks[i];
            if a == b {
                continue;
            }
            let ca = seq[i].map(|id| self.word_tf[id as usize]).unwrap_or(0);
            let cb = seq[i + 1].map(|id| self.word_tf[id as usize]).unwrap_or(0);
            if ca < 2 && cb < 2 {
                continue;
            }
            let before = self.local_spmi(&seq, i, i + 1);
            seq.swap(i, i + 1);
            let after = self.local_spmi(&seq, i, i + 1);
            seq.swap(i, i + 1);
            gains.push((after - before, i - 1, a.clone(), b.clone()));
        }
        gains
    }
}

/// Topic-invariant Delexicalized Skeleton Model (auto-discovered function words + productive affixes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DelexSkeletonModel {
    pub func_words: AHashSet<String>,
    pub prefixes: Vec<String>,
    pub suffixes: Vec<String>,
    pub skel_vocab: AHashMap<String, u32>,
    pub max_gap: usize,
    pub alpha: f64,
    pub pair_counts: Vec<AHashMap<u64, u32>>,
    pub left_counts: Vec<Vec<u32>>,
    pub right_counts: Vec<Vec<u32>>,
    pub totals: Vec<u64>,
    pub tri_counts: AHashMap<u64, u32>,
    pub bi_counts: AHashMap<u64, u32>,
    pub uni_counts: Vec<u32>,
    pub uni_total: u64,
}

impl DelexSkeletonModel {
    pub fn fit(texts: &[String], top_func: usize, top_affix: usize) -> Self {
        let mut word_tf: AHashMap<String, u32> = AHashMap::new();
        let mut word_df: AHashMap<String, u32> = AHashMap::new();
        let mut pref_types: AHashMap<String, AHashSet<String>> = AHashMap::new();
        let mut suf_types: AHashMap<String, AHashSet<String>> = AHashMap::new();
        let mut n_docs: usize = 0;

        for t in texts {
            let toks = tokenize_words(t);
            if toks.is_empty() {
                continue;
            }
            n_docs += 1;
            let mut seen_doc: AHashSet<&str> = AHashSet::new();
            for w in &toks {
                *word_tf.entry(w.clone()).or_insert(0) += 1;
                if seen_doc.insert(w.as_str()) {
                    *word_df.entry(w.clone()).or_insert(0) += 1;
                }
                let chars: Vec<char> = w.chars().collect();
                if chars.len() >= 5 {
                    for l in [2usize, 3usize] {
                        let p: String = chars[..l].iter().collect();
                        let p_stem: String = chars[l..].iter().collect();
                        pref_types.entry(p).or_default().insert(p_stem);

                        let s: String = chars[chars.len() - l..].iter().collect();
                        let s_stem: String = chars[..chars.len() - l].iter().collect();
                        suf_types.entry(s).or_default().insert(s_stem);
                    }
                }
            }
        }

        let min_df = ((0.01 * n_docs as f64) as u32).max(5);
        let mut func_scored: Vec<(f64, String)> = word_df
            .iter()
            .filter(|(_, &df)| df >= min_df)
            .map(|(w, &df)| {
                let tf = word_tf.get(w).copied().unwrap_or(df) as f64;
                let burst = (tf / df as f64).max(1.0);
                (df as f64 / burst.sqrt(), w.clone())
            })
            .collect();
        func_scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        let func_words: AHashSet<String> = func_scored
            .into_iter()
            .take(top_func)
            .map(|(_, w)| w)
            .collect();

        let mut pref_scored: Vec<(usize, String)> = pref_types
            .into_iter()
            .filter(|(_, stems)| stems.len() >= 8)
            .map(|(aff, stems)| (stems.len(), aff))
            .collect();
        pref_scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut prefixes: Vec<String> = pref_scored
            .into_iter()
            .take(top_affix)
            .map(|(_, a)| a)
            .collect();
        prefixes.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()).then_with(|| a.cmp(b)));

        let mut suf_scored: Vec<(usize, String)> = suf_types
            .into_iter()
            .filter(|(_, stems)| stems.len() >= 8)
            .map(|(aff, stems)| (stems.len(), aff))
            .collect();
        suf_scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut suffixes: Vec<String> = suf_scored
            .into_iter()
            .take(top_affix)
            .map(|(_, a)| a)
            .collect();
        suffixes.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()).then_with(|| a.cmp(b)));

        // Build skeleton vocab & counts
        let max_gap = 3usize;
        let alpha = 1.0;
        let mut skel_vocab: AHashMap<String, u32> = AHashMap::new();
        skel_vocab.insert("<BOS>".to_string(), BOS_ID);
        skel_vocab.insert("<EOS>".to_string(), EOS_ID);

        let mut skel_seqs: Vec<Vec<u32>> = Vec::with_capacity(texts.len());
        let mut uni_counts: Vec<u32> = vec![0, 0];
        let mut uni_total: u64 = 0;

        for t in texts {
            let sk = skeletonize_with(&func_words, &prefixes, &suffixes, t);
            if sk.is_empty() {
                continue;
            }
            let mut ids = Vec::with_capacity(sk.len());
            for tok in sk {
                let id = if let Some(&existing) = skel_vocab.get(&tok) {
                    existing
                } else {
                    let next = skel_vocab.len() as u32;
                    skel_vocab.insert(tok, next);
                    uni_counts.push(0);
                    next
                };
                uni_counts[id as usize] += 1;
                uni_total += 1;
                ids.push(id);
            }
            uni_counts[EOS_ID as usize] += 1;
            uni_total += 1;
            skel_seqs.push(ids);
        }

        let v_len = skel_vocab.len();
        let mut pair_counts: Vec<AHashMap<u64, u32>> = vec![AHashMap::new(); max_gap];
        let mut left_counts: Vec<Vec<u32>> = vec![vec![0u32; v_len]; max_gap];
        let mut right_counts: Vec<Vec<u32>> = vec![vec![0u32; v_len]; max_gap];
        let mut totals: Vec<u64> = vec![0; max_gap];
        let mut tri_counts: AHashMap<u64, u32> = AHashMap::new();
        let mut bi_counts: AHashMap<u64, u32> = AHashMap::new();

        for ids in &skel_seqs {
            // Trigram counts
            let mut seq3 = Vec::with_capacity(ids.len() + 3);
            seq3.push(BOS_ID);
            seq3.push(BOS_ID);
            seq3.extend_from_slice(ids);
            seq3.push(EOS_ID);
            for i in 2..seq3.len() {
                *tri_counts
                    .entry(pack3(seq3[i - 2], seq3[i - 1], seq3[i]))
                    .or_insert(0) += 1;
                *bi_counts.entry(pack2(seq3[i - 2], seq3[i - 1])).or_insert(0) += 1;
            }

            // Skip-gram counts
            let mut seq2 = Vec::with_capacity(ids.len() + 2);
            seq2.push(BOS_ID);
            seq2.extend_from_slice(ids);
            seq2.push(EOS_ID);
            let l = seq2.len();
            for d in 1..=max_gap {
                if l <= d {
                    continue;
                }
                let gi = d - 1;
                let pc = &mut pair_counts[gi];
                let lc = &mut left_counts[gi];
                let rc = &mut right_counts[gi];
                for i in 0..(l - d) {
                    let u = seq2[i];
                    let v = seq2[i + d];
                    *pc.entry(pack2(u, v)).or_insert(0) += 1;
                    lc[u as usize] += 1;
                    rc[v as usize] += 1;
                    totals[gi] += 1;
                }
            }
        }

        Self {
            func_words,
            prefixes,
            suffixes,
            skel_vocab,
            max_gap,
            alpha,
            pair_counts,
            left_counts,
            right_counts,
            totals,
            tri_counts,
            bi_counts,
            uni_counts,
            uni_total,
        }
    }

    pub fn skeletonize(&self, text: &str) -> Vec<String> {
        skeletonize_with(&self.func_words, &self.prefixes, &self.suffixes, text)
    }

    pub fn score(&self, text: &str) -> f64 {
        let sk = self.skeletonize(text);
        if sk.is_empty() {
            return -10.0;
        }
        let mut ids: Vec<Option<u32>> = Vec::with_capacity(sk.len());
        for tok in &sk {
            ids.push(self.skel_vocab.get(tok).copied());
        }

        // 1. Skeleton skip-gram sPMI
        let mut seq2: Vec<Option<u32>> = Vec::with_capacity(ids.len() + 2);
        seq2.push(Some(BOS_ID));
        seq2.extend_from_slice(&ids);
        seq2.push(Some(EOS_ID));
        let l = seq2.len();
        let mut num = 0.0;
        let mut den = 0.0;
        for d in 1..=self.max_gap {
            let gi = d - 1;
            let tot = self.totals[gi];
            if tot == 0 || l <= d {
                continue;
            }
            let wd = 1.0 / d as f64;
            for i in 0..(l - d) {
                let spmi = match (seq2[i], seq2[i + d]) {
                    (Some(u), Some(v)) => {
                        let c = self.pair_counts[gi]
                            .get(&pack2(u, v))
                            .copied()
                            .unwrap_or(0) as f64;
                        let exp = (self.left_counts[gi][u as usize] as f64
                            * self.right_counts[gi][v as usize] as f64)
                            / tot as f64;
                        ((c + self.alpha) / (exp + self.alpha)).log2()
                    }
                    _ => 0.0,
                };
                num += wd * spmi;
                den += wd;
            }
        }
        let spmi_score = num / den.max(1e-9);

        // 2. Skeleton trigram SLOR
        let mut seq3: Vec<Option<u32>> = Vec::with_capacity(ids.len() + 3);
        seq3.push(Some(BOS_ID));
        seq3.push(Some(BOS_ID));
        seq3.extend_from_slice(&ids);
        seq3.push(Some(EOS_ID));

        let v_size = self.skel_vocab.len().max(2) as f64;
        let u_den = self.uni_total as f64 + v_size;
        let mut slor_sum = 0.0;
        for i in 2..seq3.len() {
            let (p3, p1) = match (seq3[i - 2], seq3[i - 1], seq3[i]) {
                (Some(a), Some(b), Some(c)) => {
                    let c3 = self.tri_counts.get(&pack3(a, b, c)).copied().unwrap_or(0) as f64;
                    let c2 = self.bi_counts.get(&pack2(a, b)).copied().unwrap_or(0) as f64;
                    let c1 = self.uni_counts[c as usize] as f64;
                    ((c3 + 0.2) / (c2 + 0.2 * v_size), (c1 + 1.0) / u_den)
                }
                (_, _, Some(c)) => {
                    let c1 = self.uni_counts[c as usize] as f64;
                    (0.2 / (0.2 * v_size), (c1 + 1.0) / u_den)
                }
                _ => (1.0 / v_size, 1.0 / u_den),
            };
            slor_sum += p3.log2() - p1.log2();
        }
        let slor_score = slor_sum / (seq3.len() - 2).max(1) as f64;
        0.6 * spmi_score + 0.4 * slor_score
    }
}

fn skeletonize_with(
    func_words: &AHashSet<String>,
    prefixes: &[String],
    suffixes: &[String],
    text: &str,
) -> Vec<String> {
    let toks = tokenize_words(text);
    let mut out = Vec::with_capacity(toks.len());
    for w in toks {
        if func_words.contains(&w) {
            out.push(w);
        } else {
            let w_chars = w.chars().count();
            let mut pre: Option<&str> = None;
            let mut suf: Option<&str> = None;
            if w_chars >= 5 {
                for p in prefixes {
                    if w.starts_with(p.as_str()) && w_chars >= p.chars().count() + 2 {
                        pre = Some(p.as_str());
                        break;
                    }
                }
                for s in suffixes {
                    if w.ends_with(s.as_str()) && w_chars >= s.chars().count() + 2 {
                        suf = Some(s.as_str());
                        break;
                    }
                }
            }
            match (pre, suf) {
                (Some(p), Some(s)) => out.push(format!("{p}-<C>-{s}")),
                (None, Some(s)) => out.push(format!("<C>-{s}")),
                (Some(p), None) => out.push(format!("{p}-<C>")),
                (None, None) => out.push("<C>".to_string()),
            }
        }
    }
    out
}

/// Space-optional gapped character / sound-class skip-grams (catches non-concatenative roots,
/// vowel harmony, circumfixes, and works on continuous audio IPA/SCA streams).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharSkipSkelegramModel {
    pub alpha: f64,
    pub pat_counts: Vec<AHashMap<u64, u32>>,
    pub left_counts: Vec<AHashMap<u64, u32>>,
    pub right_counts: Vec<AHashMap<u32, u32>>,
    pub totals: Vec<u64>,
}

const CHAR_SKIP_PATTERNS: [&[usize]; 6] = [
    &[0, 1],
    &[0, 2],
    &[0, 3],
    &[0, 1, 2],
    &[0, 1, 3],
    &[0, 2, 4],
];

#[inline]
fn pack_c2(a: char, b: char) -> u64 {
    ((a as u64) << 21) | (b as u64)
}

#[inline]
fn pack_c3(a: char, b: char, c: char) -> u64 {
    ((a as u64) << 42) | ((b as u64) << 21) | (c as u64)
}

impl CharSkipSkelegramModel {
    pub fn fit(preprocessed_nospace: &[String], alpha: f64) -> Self {
        let n_pat = CHAR_SKIP_PATTERNS.len();
        let mut pat_counts: Vec<AHashMap<u64, u32>> = vec![AHashMap::new(); n_pat];
        let mut left_counts: Vec<AHashMap<u64, u32>> = vec![AHashMap::new(); n_pat];
        let mut right_counts: Vec<AHashMap<u32, u32>> = vec![AHashMap::new(); n_pat];
        let mut totals: Vec<u64> = vec![0; n_pat];

        for s in preprocessed_nospace {
            let mut seq: Vec<char> = Vec::with_capacity(s.chars().count() + 2);
            seq.push('^');
            seq.extend(s.chars().filter(|c| !c.is_whitespace()));
            seq.push('$');
            if seq.len() < 7 {
                continue;
            }
            let l = seq.len();
            for (pi, pat) in CHAR_SKIP_PATTERNS.iter().enumerate() {
                let span = pat[pat.len() - 1];
                if l <= span {
                    continue;
                }
                let pc = &mut pat_counts[pi];
                if pat.len() == 2 {
                    let (o0, o1) = (pat[0], pat[1]);
                    for i in 0..(l - span) {
                        *pc.entry(pack_c2(seq[i + o0], seq[i + o1])).or_insert(0) += 1;
                    }
                } else {
                    let (o0, o1, o2) = (pat[0], pat[1], pat[2]);
                    for i in 0..(l - span) {
                        *pc.entry(pack_c3(seq[i + o0], seq[i + o1], seq[i + o2]))
                            .or_insert(0) += 1;
                    }
                }
            }
        }

        for pi in 0..n_pat {
            let lc = &mut left_counts[pi];
            let rc = &mut right_counts[pi];
            let mut tot: u64 = 0;
            for (&packed, &cnt) in &pat_counts[pi] {
                let left = packed >> 21;
                let right = (packed & 0x1F_FFFF) as u32;
                *lc.entry(left).or_insert(0) += cnt;
                *rc.entry(right).or_insert(0) += cnt;
                tot += cnt as u64;
            }
            totals[pi] = tot;
        }

        Self {
            alpha,
            pat_counts,
            left_counts,
            right_counts,
            totals,
        }
    }

    pub fn score(&self, preprocessed: &str) -> f64 {
        let mut seq: Vec<char> = Vec::with_capacity(preprocessed.chars().count() + 2);
        seq.push('^');
        seq.extend(preprocessed.chars().filter(|c| !c.is_whitespace()));
        seq.push('$');
        if seq.len() < 5 {
            return -10.0;
        }
        let l = seq.len();
        let mut sum_pat = 0.0;
        let mut active = 0usize;
        for (pi, pat) in CHAR_SKIP_PATTERNS.iter().enumerate() {
            let span = pat[pat.len() - 1];
            let tot = self.totals[pi];
            if tot == 0 || l <= span {
                continue;
            }
            let cnt = l - span;
            let pc = &self.pat_counts[pi];
            let lc = &self.left_counts[pi];
            let rc = &self.right_counts[pi];
            let mut tot_spmi = 0.0;
            for i in 0..cnt {
                let packed = if pat.len() == 2 {
                    pack_c2(seq[i + pat[0]], seq[i + pat[1]])
                } else {
                    pack_c3(seq[i + pat[0]], seq[i + pat[1]], seq[i + pat[2]])
                };
                let left = packed >> 21;
                let right = (packed & 0x1F_FFFF) as u32;
                let c = pc.get(&packed).copied().unwrap_or(0) as f64;
                let l_cnt = lc.get(&left).copied().unwrap_or(0) as f64;
                let r_cnt = rc.get(&right).copied().unwrap_or(0) as f64;
                let exp = (l_cnt * r_cnt) / tot as f64;
                tot_spmi += ((c + self.alpha) / (exp + self.alpha)).log2();
            }
            sum_pat += tot_spmi / cnt as f64;
            active += 1;
        }
        if active == 0 {
            0.0
        } else {
            sum_pat / active as f64
        }
    }
}
