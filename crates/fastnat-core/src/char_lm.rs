use ahash::AHashMap;
use serde::{Deserialize, Serialize};

const START_CH: char = '\u{0002}';
const END_CH: char = '\u{0003}';

/// Interpolated Witten-Bell character n-gram language model (orders 1..=5).
/// Supports mean log-prob (LL), SLOR (unigram-cancelled coherence), and step-by-step surprisals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterpolatedCharWB {
    pub order: usize,
    pub uni_counts: AHashMap<char, u32>,
    pub uni_total: u64,
    pub vocab_size: usize,
    /// Orders 2..=order stored at index `k - 2`.
    pub counts: Vec<AHashMap<String, u32>>,
    pub ctx_totals: Vec<AHashMap<String, u32>>,
    pub ctx_types: Vec<AHashMap<String, u32>>,
}

impl InterpolatedCharWB {
    pub fn fit(preprocessed_texts: &[String], order: usize) -> Self {
        let order = order.clamp(2, 6);
        let levels = order - 1;
        let mut uni_counts: AHashMap<char, u32> = AHashMap::new();
        let mut uni_total: u64 = 0;
        let mut counts: Vec<AHashMap<String, u32>> = vec![AHashMap::new(); levels];

        for s in preprocessed_texts {
            if s.is_empty() {
                continue;
            }
            let mut seq: Vec<char> = Vec::with_capacity(s.chars().count() + order);
            for _ in 0..(order - 1) {
                seq.push(START_CH);
            }
            for ch in s.chars() {
                seq.push(ch);
                *uni_counts.entry(ch).or_insert(0) += 1;
                uni_total += 1;
            }
            seq.push(END_CH);
            *uni_counts.entry(END_CH).or_insert(0) += 1;
            uni_total += 1;

            let start = order - 1;
            let mut key = String::with_capacity(order * 4);
            for k in 2..=order {
                let map = &mut counts[k - 2];
                for i in start..seq.len() {
                    key.clear();
                    for &c in &seq[(i + 1 - k)..=i] {
                        key.push(c);
                    }
                    *map.entry(key.clone()).or_insert(0) += 1;
                }
            }
        }

        let mut ctx_totals: Vec<AHashMap<String, u32>> = vec![AHashMap::new(); levels];
        let mut ctx_types: Vec<AHashMap<String, u32>> = vec![AHashMap::new(); levels];
        for lvl in 0..levels {
            for (ng, &cnt) in &counts[lvl] {
                if let Some((last_idx, _)) = ng.char_indices().next_back() {
                    let ctx = &ng[..last_idx];
                    *ctx_totals[lvl].entry(ctx.to_string()).or_insert(0) += cnt;
                    *ctx_types[lvl].entry(ctx.to_string()).or_insert(0) += 1;
                }
            }
        }

        let vocab_size = uni_counts.len().max(2);
        Self {
            order,
            uni_counts,
            uni_total,
            vocab_size,
            counts,
            ctx_totals,
            ctx_types,
        }
    }

    #[inline]
    fn p1(&self, ch: char) -> f64 {
        let c = self.uni_counts.get(&ch).copied().unwrap_or(0) as f64;
        (c + 1.0) / (self.uni_total as f64 + self.vocab_size as f64)
    }

    fn prob_at(&self, seq: &[char], idx: usize, ng_buf: &mut String, ctx_buf: &mut String) -> f64 {
        let mut p = self.p1(seq[idx]);
        for k in 2..=self.order {
            let lvl = k - 2;
            ctx_buf.clear();
            for &c in &seq[(idx + 1 - k)..idx] {
                ctx_buf.push(c);
            }
            let Some(&tot) = self.ctx_totals[lvl].get(ctx_buf.as_str()) else {
                break;
            };
            if tot == 0 {
                break;
            }
            let ntypes = self.ctx_types[lvl].get(ctx_buf.as_str()).copied().unwrap_or(1) as f64;
            ng_buf.clear();
            ng_buf.push_str(ctx_buf);
            ng_buf.push(seq[idx]);
            let c = self.counts[lvl].get(ng_buf.as_str()).copied().unwrap_or(0) as f64;
            p = (c + ntypes * p) / (tot as f64 + ntypes);
        }
        p
    }

    /// Returns `(cond_surprisals, uni_surprisals)` in bits for a preprocessed string.
    pub fn surprisals(&self, preprocessed: &str) -> (Vec<f64>, Vec<f64>) {
        if preprocessed.is_empty() {
            return (vec![15.0], vec![5.0]);
        }
        let mut seq: Vec<char> = Vec::with_capacity(preprocessed.chars().count() + self.order);
        for _ in 0..(self.order - 1) {
            seq.push(START_CH);
        }
        seq.extend(preprocessed.chars());
        seq.push(END_CH);

        let start = self.order - 1;
        let n = seq.len() - start;
        let mut h_cond = Vec::with_capacity(n);
        let mut h_uni = Vec::with_capacity(n);
        let mut ng_buf = String::with_capacity(self.order * 4);
        let mut ctx_buf = String::with_capacity(self.order * 4);

        for i in start..seq.len() {
            let p = self.prob_at(&seq, i, &mut ng_buf, &mut ctx_buf);
            let p1 = self.p1(seq[i]);
            h_cond.push(-(p.max(1e-12)).log2());
            h_uni.push(-(p1.max(1e-12)).log2());
        }
        (h_cond, h_uni)
    }

    pub fn score_ll_and_slor(&self, preprocessed: &str) -> (f64, f64, Vec<f64>) {
        let (h, h1) = self.surprisals(preprocessed);
        let n = h.len().max(1) as f64;
        let sum_h: f64 = h.iter().sum();
        let sum_diff: f64 = h1.iter().zip(h.iter()).map(|(u, c)| u - c).sum();
        (-sum_h / n, sum_diff / n, h)
    }
}

/// Two-sided Typical-Set + Uniform Information Density (UID) scorer calibrated on held-out text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharTypicalityUID {
    pub mu_mean: f64,
    pub sd_mean: f64,
    pub mu_p95: f64,
    pub sd_p95: f64,
    pub mu_jump: f64,
    pub sd_jump: f64,
}

impl CharTypicalityUID {
    pub fn fit(lm: &InterpolatedCharWB, cal_preprocessed: &[String]) -> Self {
        let mut means = Vec::new();
        let mut spikes = Vec::new();
        let mut jumps = Vec::new();

        for s in cal_preprocessed {
            let (h, _) = lm.surprisals(s);
            if h.len() < 4 {
                continue;
            }
            let (m, p95, jmp) = Self::extract_stats(&h);
            means.push(m);
            spikes.push(p95);
            jumps.push(jmp);
        }

        let (mu_mean, sd_mean) = mean_pstdev(&means, 3.0, 0.15);
        let (mu_p95, sd_p95) = mean_pstdev(&spikes, 6.0, 0.30);
        let (mu_jump, sd_jump) = mean_pstdev(&jumps, 2.0, 0.15);

        Self {
            mu_mean,
            sd_mean,
            mu_p95,
            sd_p95,
            mu_jump,
            sd_jump,
        }
    }

    fn extract_stats(h: &[f64]) -> (f64, f64, f64) {
        let n = h.len().max(1) as f64;
        let m = h.iter().sum::<f64>() / n;
        let mut sorted = h.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p95_idx = ((0.95 * (sorted.len().saturating_sub(1)) as f64) as usize).min(sorted.len() - 1);
        let p95 = sorted[p95_idx];
        let jmp = if h.len() >= 2 {
            let sq: f64 = h.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
            (sq / (h.len() - 1) as f64).sqrt()
        } else {
            0.0
        };
        (m, p95, jmp)
    }

    pub fn score_from_surprisals(&self, h: &[f64]) -> f64 {
        if h.len() < 2 {
            return -10.0;
        }
        let (m, p95, jmp) = Self::extract_stats(h);
        let z_m = ((m - self.mu_mean) / self.sd_mean).abs();
        let z_p95 = ((p95 - self.mu_p95) / self.sd_p95).max(0.0);
        let z_j = ((jmp - self.mu_jump) / self.sd_jump).abs();
        -(z_m + 0.7 * z_p95 + 0.4 * z_j)
    }
}

pub fn mean_pstdev(vals: &[f64], default_mu: f64, min_sd: f64) -> (f64, f64) {
    if vals.is_empty() {
        return (default_mu, min_sd.max(0.5));
    }
    let mu = vals.iter().sum::<f64>() / vals.len() as f64;
    if vals.len() < 3 {
        return (mu, min_sd.max(0.5));
    }
    let var = vals.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / vals.len() as f64;
    (mu, var.sqrt().max(min_sd))
}
