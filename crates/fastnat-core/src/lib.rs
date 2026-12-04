pub mod char_lm;
pub mod chrf;
pub mod phonetic;
pub mod skelegram;
pub mod span;
pub mod text;

use std::collections::BTreeMap;

use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::char_lm::{mean_pstdev, CharTypicalityUID, InterpolatedCharWB};
use crate::chrf::chrf_pp;
use crate::phonetic::{apply_g2p, learn_calibrated_g2p, to_sca_stream};
use crate::skelegram::{CharSkipSkelegramModel, DelexSkeletonModel, WordSkelegramModel};
use crate::span::{
    find_contiguous_loops, localize_naturalness_spans, word_mean_surprisal, NatSpanReport,
};
use crate::text::{char_script_id, norm_text, surface_tokens, tokenize_words, SplitMix64};

pub const LATEST_VERSION: &str = "1.0.0";
pub const SUPPORTED_VERSIONS: &[&str] = &["latest", "1.0", "1.0.0"];
const BINARY_MAGIC: &[u8; 4] = b"FNAT";
const BINARY_FORMAT_VERSION: u32 = 1;

pub use chrf::chrf_pp as chrf_pp_score;
pub use phonetic::{
    apply_g2p as apply_calibrated_g2p, learn_calibrated_g2p as fit_calibrated_g2p,
    to_sca_stream as normalize_to_sca,
};
pub use span::{NatSpanFlag as SpanFlag, NatSpanReport as SpanReport};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CorpusMode {
    /// Standard orthographic monolingual text corpus (default).
    Orthographic,
    /// Universal multi-script articulatory Sound Class stream (space-stripped; bridges divergent orthographies / zero-calibration audio IPA).
    PhoneticSca,
    /// Calibrated G2P projection into a universal phone recognizer's IPA dialect (fit corpus is raw audio IPA; scored hypotheses are written text projected via `g2p_map`).
    PhoneticG2p,
}

impl Default for CorpusMode {
    fn default() -> Self {
        Self::Orthographic
    }
}

#[derive(Debug, Clone)]
pub struct FitOptions {
    pub version: String,
    pub mode: CorpusMode,
    /// Max evenly stratified lines used for fitting (default `Some(4000)` for fast WASM fit).
    pub index_cap: Option<usize>,
    /// Max held-out lines used for internal conformal calibration (default `200`).
    pub max_cal: usize,
    /// Optional calibrated grapheme-to-IPA map (required when `mode == CorpusMode::PhoneticG2p`).
    pub g2p_map: Option<BTreeMap<String, String>>,
    /// Deterministic RNG seed for internal calibration split.
    pub seed: u64,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            version: "latest".to_string(),
            mode: CorpusMode::Orthographic,
            index_cap: Some(4000),
            max_cal: 200,
            g2p_map: None,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NaturalnessBreakdown {
    pub engine_version: String,
    pub mode: CorpusMode,
    /// Composite length-shrunk z-score naturalness (higher = more natural).
    pub total: f64,
    /// Empirical conformal p-value in `(0, 1]` against held-out natural corpus lines.
    pub conformal_p: f64,
    /// Interpolated Witten-Bell char 5-gram mean log-prob (bits/char).
    pub char_wb_ll: f64,
    /// Character 5-gram SLOR (unigram-cancelled coherence).
    pub char_slor: f64,
    /// Two-sided Typical-Set + UID surprisal-contour score.
    pub char_typicality: f64,
    /// Bayesian-shrunk C-score (sPMI) word skip-grams (d=1..3).
    pub skelegram_spmi: f64,
    /// Tail-risk sPMI (catches localized calques & missing function words).
    pub skelegram_tail_spmi: f64,
    /// Dispersion-weighted sPMI (emphasizes distributed grammatical anchors).
    pub skelegram_disp_spmi: f64,
    /// Topic-free delexicalized function-word + productive-affix skeleton score.
    pub skelegram_delex: f64,
    /// Space-optional gapped character / sound-class skip-gram sPMI.
    pub skelegram_char_skip: f64,
    /// Contiguous repeat-loop penalty (0.0 for normal text, negative for loops).
    pub loop_penalty: f64,
    /// Per-lens standardized z-scores `[wb, slor, tailSpmi, delex, typ, spmi, charSkip]`.
    pub lens_z: [f64; 7],
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PickBestMode {
    /// Keep candidates within `mbr_margin` chrF++ of top MBR consensus, break ties with FastNat (default).
    MbrGated,
    /// Linear z-score blend: `(1 - nat_weight) * z_mbr + nat_weight * z_nat`.
    MbrBlend,
    /// Pure monolingual FastNat ranking (zero consensus).
    NaturalnessOnly,
}

impl Default for PickBestMode {
    fn default() -> Self {
        Self::MbrGated
    }
}

#[derive(Debug, Clone)]
pub struct PickBestOptions {
    pub mode: PickBestMode,
    /// Weight on FastNat z-score in `MbrBlend` mode (0..1, default `0.30`).
    pub nat_weight: f64,
    /// chrF++ margin below top MBR consensus for `MbrGated` tie-breaking (default `2.0`).
    pub mbr_margin: f64,
}

impl Default for PickBestOptions {
    fn default() -> Self {
        Self {
            mode: PickBestMode::MbrGated,
            nat_weight: 0.30,
            mbr_margin: 2.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateNaturalnessRank {
    pub index: usize,
    pub text: String,
    pub combined_score: f64,
    pub mbr_score: f64,
    pub breakdown: NaturalnessBreakdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PickBestResult {
    pub engine_version: String,
    pub best_text: String,
    pub best_index: usize,
    pub final_breakdown: NaturalnessBreakdown,
    pub ranked: Vec<CandidateNaturalnessRank>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PassageNaturalnessReport {
    pub engine_version: String,
    pub line_count: usize,
    pub mean_total: f64,
    pub median_total: f64,
    pub p10_total: f64,
    pub mean_conformal_p: f64,
    pub flagged_indices: Vec<usize>,
    pub line_scores: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BinaryEnvelope {
    format_version: u32,
    engine_version: String,
    scorer: FastNat,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastNat {
    engine_version: String,
    mode: CorpusMode,
    corpus_size: usize,
    g2p_map: Option<BTreeMap<String, String>>,
    char_lm: InterpolatedCharWB,
    char_typ: CharTypicalityUID,
    word_skel: WordSkelegramModel,
    delex: DelexSkeletonModel,
    char_skip: CharSkipSkelegramModel,
    seen_words: AHashMap<String, u32>,
    allowed_scripts: AHashSet<u8>,
    /// Mean/std stats for `[wb, slor, tail_spmi, delex, typ, spmi, char_skip]`.
    comp_stats: [(f64, f64); 7],
    cal_totals: Vec<f64>,
    word_mean_thr: f64,
    swap_gain_thr: f64,
}

pub fn resolve_version(selector: &str) -> Result<&'static str, String> {
    match selector.trim() {
        "" | "latest" | "1.0" | "1.0.0" => Ok(LATEST_VERSION),
        other => Err(format!(
            "Unsupported FastNat version '{other}'. Supported versions: {}",
            SUPPORTED_VERSIONS.join(", ")
        )),
    }
}

impl FastNat {
    pub fn fit(texts: &[&str], opts: &FitOptions) -> Result<Self, String> {
        let ver = resolve_version(&opts.version)?;
        let mut clean: Vec<String> = texts
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
        if clean.len() < 8 {
            return Err(format!(
                "FastNat requires at least 8 non-empty monolingual corpus lines (got {})",
                clean.len()
            ));
        }

        // Evenly stratify if index_cap is set
        if let Some(cap) = opts.index_cap {
            if cap > 0 && clean.len() > cap {
                let step = clean.len() as f64 / cap as f64;
                clean = (0..cap)
                    .map(|k| clean[((k as f64 * step) as usize).min(clean.len() - 1)].clone())
                    .collect();
            }
        }
        let corpus_size = clean.len();

        // Deterministic held-out calibration split (20% capped at max_cal)
        let mut idx: Vec<usize> = (0..clean.len()).collect();
        let mut rng = SplitMix64::new(opts.seed);
        rng.shuffle(&mut idx);
        let mut cal_n = (clean.len() / 5).clamp(8, opts.max_cal.max(8));
        if clean.len().saturating_sub(cal_n) < 12 {
            cal_n = (clean.len() / 4).max(4);
        }
        let cal_set: AHashSet<usize> = idx[..cal_n].iter().copied().collect();
        let fit_raw: Vec<String> = clean
            .iter()
            .enumerate()
            .filter(|(i, _)| !cal_set.contains(i))
            .map(|(_, s)| s.clone())
            .collect();
        let cal_raw: Vec<String> = idx[..cal_n].iter().map(|&i| clean[i].clone()).collect();

        // Preprocess corpus strings for char LM / char-skip according to mode
        let preprocess_corpus = |s: &str| -> String {
            match opts.mode {
                CorpusMode::Orthographic => norm_text(s),
                CorpusMode::PhoneticSca => to_sca_stream(s, false),
                CorpusMode::PhoneticG2p => s.chars().filter(|c| !c.is_whitespace()).collect(),
            }
        };

        let fit_prep: Vec<String> = fit_raw.iter().map(|s| preprocess_corpus(s)).collect();
        let cal_prep: Vec<String> = cal_raw.iter().map(|s| preprocess_corpus(s)).collect();

        let char_lm = InterpolatedCharWB::fit(&fit_prep, 5);
        let char_typ = CharTypicalityUID::fit(&char_lm, &cal_prep);
        let char_skip = CharSkipSkelegramModel::fit(&fit_prep, 0.5);

        let is_phonetic = !matches!(opts.mode, CorpusMode::Orthographic);
        let word_skel = if is_phonetic {
            WordSkelegramModel::fit(&[], 3, 0.5)
        } else {
            WordSkelegramModel::fit(&fit_raw, 3, 0.5)
        };
        let delex = if is_phonetic {
            DelexSkeletonModel::fit(&[], 80, 35)
        } else {
            DelexSkeletonModel::fit(&fit_raw, 80, 35)
        };

        // Inventory of attested words and allowed script families from full clean corpus
        let mut seen_words: AHashMap<String, u32> = AHashMap::new();
        let mut script_counts: AHashMap<u8, u64> = AHashMap::new();
        if !is_phonetic {
            for t in &clean {
                for w in tokenize_words(t) {
                    *seen_words.entry(w).or_insert(0) += 1;
                }
                for ch in norm_text(t).chars() {
                    let sid = char_script_id(ch);
                    if sid != 0 {
                        *script_counts.entry(sid).or_insert(0) += 1;
                    }
                }
            }
        }
        let tot_sc: u64 = script_counts.values().sum::<u64>().max(1);
        let allowed_scripts: AHashSet<u8> = script_counts
            .into_iter()
            .filter(|(_, c)| (*c as f64 / tot_sc as f64) >= 0.01)
            .map(|(sid, _)| sid)
            .collect();

        // Compute raw lens values on held-out calibration slice
        let mut raw_cols: [Vec<f64>; 7] = Default::default();
        let mut cal_raw_rows: Vec<([f64; 7], usize, f64)> = Vec::with_capacity(cal_raw.len());
        let mut cal_word_means: Vec<f64> = Vec::new();
        let mut cal_swap_gains: Vec<f64> = Vec::new();

        for (raw_t, prep_t) in cal_raw.iter().zip(cal_prep.iter()) {
            let (wb, slor, h) = char_lm.score_ll_and_slor(prep_t);
            let typ = char_typ.score_from_surprisals(&h);
            let cskip = char_skip.score(prep_t);
            let (spmi, tail_spmi, dx, n_tok) = if is_phonetic {
                (0.0, 0.0, 0.0, prep_t.chars().count() / 4)
            } else {
                let (s, _disp, tail) = word_skel.score_all(raw_t);
                let d = delex.score(raw_t);
                (s, tail, d, tokenize_words(raw_t).len())
            };
            let vals = [wb, slor, tail_spmi, dx, typ, spmi, cskip];
            for (k, &v) in vals.iter().enumerate() {
                raw_cols[k].push(v);
            }
            let lp = Self::loop_penalty_of(raw_t, is_phonetic);
            cal_raw_rows.push((vals, n_tok, lp));

            if !is_phonetic {
                for tok in surface_tokens(raw_t) {
                    if tok.is_all_digits
                        || tok.folded.chars().count() < 5
                        || seen_words.get(&tok.folded).copied().unwrap_or(0) >= 2
                    {
                        continue;
                    }
                    cal_word_means.push(word_mean_surprisal(&char_lm, &tok.folded));
                }
                for (g, _, _, _) in word_skel.swap_gains(raw_t) {
                    cal_swap_gains.push(g);
                }
            }
        }

        let mut comp_stats = [(0.0, 1.0); 7];
        for k in 0..7 {
            comp_stats[k] = mean_pstdev(&raw_cols[k], 0.0, 1e-4);
        }

        let mut cal_totals: Vec<f64> = cal_raw_rows
            .iter()
            .map(|(vals, n_tok, lp)| {
                let zs = Self::standardize_with(&comp_stats, vals);
                Self::combine_z(&zs, *n_tok, *lp, is_phonetic)
            })
            .collect();
        cal_totals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        // Conformal span thresholds
        cal_word_means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let word_mean_thr = if let Some(&qmax) = cal_word_means.last() {
            let q995 = cal_word_means[((0.995 * cal_word_means.len() as f64) as usize)
                .min(cal_word_means.len() - 1)];
            let margin = if corpus_size < 150 { 1.0 } else { 0.45 };
            (q995 + margin).max(qmax + 0.2 * margin)
        } else {
            7.0
        };

        cal_swap_gains.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let swap_gain_thr = if let Some(&qmax) = cal_swap_gains.last() {
            let q995 = cal_swap_gains[((0.995 * cal_swap_gains.len() as f64) as usize)
                .min(cal_swap_gains.len() - 1)];
            4.5f64.max(q995 + 1.5).max(qmax + 0.5)
        } else {
            6.0
        };

        Ok(Self {
            engine_version: ver.to_string(),
            mode: opts.mode.clone(),
            corpus_size,
            g2p_map: opts.g2p_map.clone(),
            char_lm,
            char_typ,
            word_skel,
            delex,
            char_skip,
            seen_words,
            allowed_scripts,
            comp_stats,
            cal_totals,
            word_mean_thr,
            swap_gain_thr,
        })
    }

    pub fn engine_version(&self) -> &str {
        &self.engine_version
    }

    pub fn corpus_size(&self) -> usize {
        self.corpus_size
    }

    pub fn mode(&self) -> &CorpusMode {
        &self.mode
    }

    fn preprocess_query(&self, text: &str) -> String {
        match self.mode {
            CorpusMode::Orthographic => norm_text(text),
            CorpusMode::PhoneticSca => to_sca_stream(text, false),
            CorpusMode::PhoneticG2p => {
                if let Some(ref map) = self.g2p_map {
                    apply_g2p(text, map)
                } else {
                    text.chars().filter(|c| !c.is_whitespace()).collect()
                }
            }
        }
    }

    fn loop_penalty_of(text: &str, is_phonetic: bool) -> f64 {
        if is_phonetic {
            return 0.0;
        }
        let toks = surface_tokens(text);
        let loops = find_contiguous_loops(&toks);
        -1.8 * loops.iter().map(|l| l.score).sum::<f64>()
    }

    fn standardize_with(stats: &[(f64, f64); 7], raw: &[f64; 7]) -> [f64; 7] {
        let mut zs = [0.0; 7];
        for k in 0..7 {
            let (mu, sd) = stats[k];
            zs[k] = ((raw[k] - mu) / sd.max(1e-4)).clamp(-6.0, 3.0);
        }
        zs
    }

    fn combine_z(zs: &[f64; 7], n_tok: usize, lp: f64, is_phonetic: bool) -> f64 {
        let conf = ((n_tok as f64) / (n_tok as f64 + 3.0)).sqrt();
        if is_phonetic {
            // [wb, slor, _, _, typ, _, char_skip]
            conf * (0.45 * zs[0] + 0.25 * zs[1] + 0.15 * zs[4] + 0.15 * zs[6]) + lp
        } else {
            // [wb, slor, tail_spmi, delex, typ, spmi, _]
            conf * (0.25 * zs[0]
                + 0.15 * zs[1]
                + 0.30 * zs[2]
                + 0.10 * zs[3]
                + 0.10 * zs[4]
                + 0.10 * zs[5])
                + lp
        }
    }

    pub fn score(&self, text: &str) -> NaturalnessBreakdown {
        let is_phonetic = !matches!(self.mode, CorpusMode::Orthographic);
        let prep = self.preprocess_query(text);
        let (wb, slor, h) = self.char_lm.score_ll_and_slor(&prep);
        let typ = self.char_typ.score_from_surprisals(&h);
        let cskip = self.char_skip.score(&prep);

        let (spmi, disp_spmi, tail_spmi, dx, n_tok) = if is_phonetic {
            (0.0, 0.0, 0.0, 0.0, prep.chars().count() / 4)
        } else {
            let (s, d, tail) = self.word_skel.score_all(text);
            let dlx = self.delex.score(text);
            (s, d, tail, dlx, tokenize_words(text).len())
        };

        let lp = Self::loop_penalty_of(text, is_phonetic);
        let raw = [wb, slor, tail_spmi, dx, typ, spmi, cskip];
        let lens_z = Self::standardize_with(&self.comp_stats, &raw);
        let total = Self::combine_z(&lens_z, n_tok, lp, is_phonetic);

        // Empirical conformal p-value
        let le = self.cal_totals.partition_point(|&v| v <= total);
        let conformal_p = (le as f64 + 1.0) / (self.cal_totals.len() as f64 + 1.0);

        let mut diagnostics = Vec::new();
        if lp < 0.0 {
            diagnostics.push("contiguous_repeat_loop".to_string());
        }
        if lens_z[0] <= -2.5 || lens_z[1] <= -2.5 {
            diagnostics.push("unusual_orthography_or_phonotactics".to_string());
        }
        if !is_phonetic && lens_z[2] <= -2.2 {
            diagnostics.push("syntactic_seam_calque".to_string());
        }
        if lens_z[4] <= -2.5 {
            diagnostics.push("atypical_information_contour".to_string());
        }

        NaturalnessBreakdown {
            engine_version: self.engine_version.clone(),
            mode: self.mode.clone(),
            total,
            conformal_p,
            char_wb_ll: wb,
            char_slor: slor,
            char_typicality: typ,
            skelegram_spmi: spmi,
            skelegram_tail_spmi: tail_spmi,
            skelegram_disp_spmi: disp_spmi,
            skelegram_delex: dx,
            skelegram_char_skip: cskip,
            loop_penalty: lp,
            lens_z,
            diagnostics,
        }
    }

    pub fn score_batch(&self, candidates: &[&str]) -> Vec<NaturalnessBreakdown> {
        candidates.iter().map(|c| self.score(c)).collect()
    }

    pub fn localize_spans(&self, text: &str) -> NatSpanReport {
        let bd = self.score(text);
        let is_phonetic = !matches!(self.mode, CorpusMode::Orthographic);
        let flags = localize_naturalness_spans(
            text,
            &self.char_lm,
            &self.word_skel,
            &self.seen_words,
            &self.allowed_scripts,
            self.corpus_size,
            self.word_mean_thr,
            self.swap_gain_thr,
            is_phonetic,
        );
        NatSpanReport {
            engine_version: self.engine_version.clone(),
            base_score: bd.total,
            conformal_p: bd.conformal_p,
            flags,
        }
    }

    /// Rerank a pool of candidate translations using `MbrGated`, `MbrBlend`, or `NaturalnessOnly`.
    pub fn pick_best(&self, candidates: &[&str], opts: &PickBestOptions) -> PickBestResult {
        if candidates.is_empty() {
            let empty_bd = self.score("");
            return PickBestResult {
                engine_version: self.engine_version.clone(),
                best_text: String::new(),
                best_index: 0,
                final_breakdown: empty_bd,
                ranked: Vec::new(),
            };
        }

        let n = candidates.len();
        let breakdowns: Vec<NaturalnessBreakdown> =
            candidates.iter().map(|c| self.score(c)).collect();

        // Pairwise chrF++ MBR consensus scores
        let mut mbr_scores = vec![0.0; n];
        if n >= 2 {
            for i in 0..n {
                if candidates[i].trim().is_empty() {
                    mbr_scores[i] = -1.0;
                    continue;
                }
                let mut sum = 0.0;
                for j in 0..n {
                    if i != j && !candidates[j].trim().is_empty() {
                        sum += chrf_pp(candidates[i], candidates[j]);
                    }
                }
                mbr_scores[i] = sum / (n - 1) as f64;
            }
        }

        let nat_vals: Vec<f64> = breakdowns.iter().map(|b| b.total).collect();
        let (m_mu, m_sd) = mean_pstdev(&mbr_scores, 0.0, 1e-4);
        let (n_mu, n_sd) = mean_pstdev(&nat_vals, 0.0, 1e-4);

        // Compute best_mbr over non-looping candidates so a degenerate repeat loop
        // (which can inflate recall-weighted chrF++ MBR!) cannot lock clean drafts out of the gate.
        let best_clean_mbr = (0..n)
            .filter(|&i| breakdowns[i].loop_penalty >= 0.0)
            .map(|i| mbr_scores[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let best_mbr = if best_clean_mbr.is_finite() {
            best_clean_mbr
        } else {
            mbr_scores
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        };

        let combined: Vec<f64> = (0..n)
            .map(|i| match opts.mode {
                PickBestMode::NaturalnessOnly => nat_vals[i],
                PickBestMode::MbrBlend => {
                    let w = opts.nat_weight.clamp(0.0, 1.0);
                    (1.0 - w) * ((mbr_scores[i] - m_mu) / m_sd)
                        + w * ((nat_vals[i] - n_mu) / n_sd)
                }
                PickBestMode::MbrGated => {
                    if n < 3 {
                        // With 2 draws MBR is symmetric; fall back directly to FastNat
                        nat_vals[i]
                    } else if breakdowns[i].loop_penalty < 0.0 {
                        // Degenerate contiguous repeat loops never win over clean gated drafts
                        -1000.0 + nat_vals[i]
                    } else if mbr_scores[i] >= best_mbr - opts.mbr_margin {
                        // Inside fidelity/consensus gate: rank by FastNat (+ tiny MBR tie-break)
                        1000.0 + nat_vals[i] + 0.001 * mbr_scores[i]
                    } else {
                        mbr_scores[i]
                    }
                }
            })
            .collect();

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            combined[b]
                .partial_cmp(&combined[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });

        let best_index = order[0];
        let ranked: Vec<CandidateNaturalnessRank> = order
            .iter()
            .map(|&i| CandidateNaturalnessRank {
                index: i,
                text: candidates[i].to_string(),
                combined_score: combined[i],
                mbr_score: mbr_scores[i],
                breakdown: breakdowns[i].clone(),
            })
            .collect();

        PickBestResult {
            engine_version: self.engine_version.clone(),
            best_text: candidates[best_index].to_string(),
            best_index,
            final_breakdown: breakdowns[best_index].clone(),
            ranked,
        }
    }

    /// Chapter / passage-level naturalness profile (ideal for register & translationese auditing).
    pub fn score_passage(&self, lines: &[&str]) -> PassageNaturalnessReport {
        if lines.is_empty() {
            return PassageNaturalnessReport {
                engine_version: self.engine_version.clone(),
                line_count: 0,
                mean_total: 0.0,
                median_total: 0.0,
                p10_total: 0.0,
                mean_conformal_p: 1.0,
                flagged_indices: Vec::new(),
                line_scores: Vec::new(),
            };
        }
        let mut scores = Vec::with_capacity(lines.len());
        let mut p_sum = 0.0;
        let mut flagged = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            let rep = self.localize_spans(line);
            scores.push(rep.base_score);
            p_sum += rep.conformal_p;
            if rep.conformal_p <= 0.05 || !rep.flags.is_empty() {
                flagged.push(i);
            }
        }
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean_total = scores.iter().sum::<f64>() / scores.len() as f64;
        let median_total = sorted[sorted.len() / 2];
        let p10_total = sorted[((0.10 * sorted.len() as f64) as usize).min(sorted.len() - 1)];

        PassageNaturalnessReport {
            engine_version: self.engine_version.clone(),
            line_count: lines.len(),
            mean_total,
            median_total,
            p10_total,
            mean_conformal_p: p_sum / lines.len() as f64,
            flagged_indices: flagged,
            line_scores: scores,
        }
    }

    /// Serialize fitted scorer to a compact version-stamped binary blob (`FNAT` magic + postcard).
    pub fn serialize(&self) -> Result<Vec<u8>, String> {
        let env = BinaryEnvelope {
            format_version: BINARY_FORMAT_VERSION,
            engine_version: self.engine_version.clone(),
            scorer: self.clone(),
        };
        let payload = postcard::to_allocvec(&env).map_err(|e| format!("serialize error: {e}"))?;
        let mut out = Vec::with_capacity(4 + payload.len());
        out.extend_from_slice(BINARY_MAGIC);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn peek_serialized_version(bytes: &[u8]) -> Result<String, String> {
        if bytes.len() < 8 || &bytes[..4] != BINARY_MAGIC {
            return Err("Invalid FastNat binary header".to_string());
        }
        let env: BinaryEnvelope =
            postcard::from_bytes(&bytes[4..]).map_err(|e| format!("decode error: {e}"))?;
        if env.format_version != BINARY_FORMAT_VERSION {
            return Err(format!(
                "Unsupported FastNat binary format version {}",
                env.format_version
            ));
        }
        Ok(env.engine_version)
    }

    pub fn deserialize(bytes: &[u8], expected_version: &str) -> Result<Self, String> {
        if bytes.len() < 8 || &bytes[..4] != BINARY_MAGIC {
            return Err("Invalid FastNat binary header".to_string());
        }
        let wanted = resolve_version(expected_version)?;
        let env: BinaryEnvelope =
            postcard::from_bytes(&bytes[4..]).map_err(|e| format!("decode error: {e}"))?;
        if env.format_version != BINARY_FORMAT_VERSION {
            return Err(format!(
                "FastNat binary format version mismatch: got {}, expected {}",
                env.format_version, BINARY_FORMAT_VERSION
            ));
        }
        if env.engine_version != wanted {
            return Err(format!(
                "FastNat engine version mismatch: blob={}, expected={}",
                env.engine_version, wanted
            ));
        }
        Ok(env.scorer)
    }

    /// Convenience helper for learning a calibrated G2P map directly.
    pub fn learn_g2p(written_lines: &[&str], asr_ipa_lines: &[&str]) -> BTreeMap<String, String> {
        learn_calibrated_g2p(written_lines, asr_ipa_lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_corpus() -> Vec<&'static str> {
        vec![
            "In the beginning God created the heavens and the earth.",
            "The earth was without form and empty, and darkness was over the surface of the deep.",
            "And God said, Let there be light, and there was light.",
            "God saw that the light was good, and he separated the light from the darkness.",
            "And Jesus said to his disciples, Do not be afraid, for I am with you always.",
            "When Jesus saw the crowds, he went up on the mountain and sat down.",
            "His disciples came to him, and he began to teach them saying:",
            "Blessed are the poor in spirit, for theirs is the kingdom of heaven.",
            "Blessed are those who mourn, for they will be comforted.",
            "Blessed are the meek, for they will inherit the earth.",
            "Blessed are those who hunger and thirst for righteousness, for they will be filled.",
            "Blessed are the merciful, for they will be shown mercy.",
            "Blessed are the pure in heart, for they will see God.",
            "Blessed are the peacemakers, for they will be called children of God.",
            "You are the salt of the earth, and you are the light of the world.",
            "Let your light shine before others, that they may see your good deeds.",
            "And Jesus went into the house and sat at the table with his disciples.",
            "Then Peter answered him and said, Lord, to whom shall we go?",
            "You have the words of eternal life, and we have come to believe and know.",
            "Jesus said to them, I am the bread of life; whoever comes to me will not hunger.",
            "Whoever believes in me will never thirst, for I have come down from heaven.",
            "Not to do my own will, but the will of him who sent me.",
            "For God so loved the world that he gave his one and only Son.",
            "Whoever believes in him shall not perish but have eternal life.",
            "Then Jesus spoke to them again, saying, I am the light of the world.",
            "Whoever follows me will never walk in darkness, but will have the light of life.",
            "And the disciples listened to his words and followed him into the village.",
            "When evening came, the disciples went down to the sea and got into a boat.",
            "They started across the sea toward Capernaum, and it was already dark.",
            "Jesus had not yet come to them, and the sea became rough because a strong wind was blowing.",
            "They saw Jesus walking on the sea and coming near the boat, and they were frightened.",
            "But he said to them, It is I; do not be afraid.",
            "Then they were glad to take him into the boat, and immediately the boat reached the land.",
            "The next day the crowd that had stayed on the other side of the sea saw him.",
            "They asked him, Rabbi, when did you get here?",
            "Jesus answered them, Truly, truly, I say to you, you are seeking me.",
            "Do not work for the food that perishes, but for the food that endures to eternal life.",
            "Then they said to him, What must we do to be doing the works of God?",
            "Jesus answered them, This is the work of God, that you believe in him whom he has sent.",
            "And he taught them many things in parables as they sat beside the sea.",
        ]
    }

    #[test]
    fn scores_natural_above_calque_loop_and_gibberish() {
        let corpus = sample_corpus();
        let scorer = FastNat::fit(&corpus, &FitOptions::default()).unwrap();

        let good = scorer.score("And Jesus said to his disciples, Do not be afraid, for I am with you.");
        let loop_bad = scorer.score("And he said to them, and he said to them, and he said to them, and he said to them.");
        let salad = scorer.score("the of and to in that he it for with is on as be at by");
        let mash = scorer.score("And Jesus xqzptk to his disciples, Do not be flrghm.");

        assert!(good.total > loop_bad.total, "good={} vs loop={}", good.total, loop_bad.total);
        assert!(good.total > salad.total, "good={} vs salad={}", good.total, salad.total);
        assert!(good.total > mash.total, "good={} vs mash={}", good.total, mash.total);
    }

    #[test]
    fn localizes_typo_loop_and_alien_script_with_zero_false_positives() {
        let corpus = sample_corpus();
        let scorer = FastNat::fit(&corpus, &FitOptions::default()).unwrap();

        let clean = scorer.localize_spans("And Jesus said to his disciples, Do not be afraid.");
        assert!(clean.flags.is_empty(), "unexpected flags on clean text: {:?}", clean.flags);

        let typo = scorer.localize_spans("And Jesus said to his disicples, Do not be afraid.");
        assert!(
            typo.flags.iter().any(|f| f.kind == "typo_repair" && f.suggested_fix.as_deref() == Some("disciples")),
            "expected typo_repair for disicples, got {:?}",
            typo.flags
        );

        let bleed = scorer.localize_spans("And Jesus said to his μαθηταί, Do not be afraid.");
        assert!(
            bleed.flags.iter().any(|f| f.kind == "script_alien"),
            "expected script_alien for Greek bleed, got {:?}",
            bleed.flags
        );

        let loop_rep = scorer.localize_spans("And he said to them, he said to them, he said to them.");
        assert!(
            loop_rep.flags.iter().any(|f| f.kind == "repeat_loop"),
            "expected repeat_loop, got {:?}",
            loop_rep.flags
        );
    }

    #[test]
    fn roundtrip_serialization_and_pick_best() {
        let corpus = sample_corpus();
        let scorer = FastNat::fit(&corpus, &FitOptions::default()).unwrap();
        let blob = scorer.serialize().unwrap();
        assert_eq!(FastNat::peek_serialized_version(&blob).unwrap(), LATEST_VERSION);
        let restored = FastNat::deserialize(&blob, "latest").unwrap();

        let q = "Blessed are the merciful, for they will see God.";
        assert!((scorer.score(q).total - restored.score(q).total).abs() < 1e-12);

        let picked = restored.pick_best(
            &[
                "the of and to in that he it for",
                "And Jesus said to his disciples, Do not be afraid.",
                "And Jesus said to his disciples, Do not be afraid, do not be afraid, do not be afraid.",
            ],
            &PickBestOptions::default(),
        );
        assert_eq!(picked.best_index, 1);
    }

    #[test]
    fn phonetic_sca_and_g2p_modes_work() {
        let corpus = sample_corpus();
        let sca_scorer = FastNat::fit(
            &corpus,
            &FitOptions {
                mode: CorpusMode::PhoneticSca,
                ..Default::default()
            },
        )
        .unwrap();
        let s1 = sca_scorer.score("And Jesus said to his disciples.");
        let s2 = sca_scorer.score("xqzp kvtg zzz qqq");
        assert!(s1.total > s2.total);

        let ipa_lines: Vec<String> = corpus.iter().map(|s| to_sca_stream(s, false).to_lowercase()).collect();
        let ipa_refs: Vec<&str> = ipa_lines.iter().map(|s| s.as_str()).collect();
        let g2p = FastNat::learn_g2p(&corpus[..20], &ipa_refs[..20]);
        assert!(!g2p.is_empty());
        let g2p_scorer = FastNat::fit(
            &ipa_refs,
            &FitOptions {
                mode: CorpusMode::PhoneticG2p,
                g2p_map: Some(g2p),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(g2p_scorer.score("Blessed are the poor in spirit.").conformal_p > 0.0);
    }
}
