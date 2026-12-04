use ahash::AHashMap;

use crate::text::tokenize_words;

/// Fast sentence-level chrF++ (char n-grams 1..=6, word n-grams 1..=2, beta = 2.0),
/// matching standard sacreBLEU chrF++ (scale 0..100) for MBR consensus reranking.
pub fn chrf_pp(hyp: &str, reference: &str) -> f64 {
    let h_chars: Vec<char> = hyp.chars().filter(|c| !c.is_whitespace()).collect();
    let r_chars: Vec<char> = reference.chars().filter(|c| !c.is_whitespace()).collect();
    if h_chars.is_empty() || r_chars.is_empty() {
        return 0.0;
    }

    let mut prec_sum = 0.0;
    let mut rec_sum = 0.0;
    let mut active_orders = 0usize;

    for n in 1..=6usize {
        if h_chars.len() < n && r_chars.len() < n {
            continue;
        }
        active_orders += 1;
        if h_chars.len() < n || r_chars.len() < n {
            continue;
        }
        let mut h_map: AHashMap<&[char], u32> = AHashMap::new();
        for w in h_chars.windows(n) {
            *h_map.entry(w).or_insert(0) += 1;
        }
        let mut r_map: AHashMap<&[char], u32> = AHashMap::new();
        for w in r_chars.windows(n) {
            *r_map.entry(w).or_insert(0) += 1;
        }
        let mut matches = 0u32;
        for (k, &hc) in &h_map {
            if let Some(&rc) = r_map.get(k) {
                matches += hc.min(rc);
            }
        }
        let h_tot = (h_chars.len() - n + 1) as f64;
        let r_tot = (r_chars.len() - n + 1) as f64;
        prec_sum += matches as f64 / h_tot;
        rec_sum += matches as f64 / r_tot;
    }

    let h_words = tokenize_words(hyp);
    let r_words = tokenize_words(reference);
    for n in 1..=2usize {
        if h_words.len() < n && r_words.len() < n {
            continue;
        }
        active_orders += 1;
        if h_words.len() < n || r_words.len() < n {
            continue;
        }
        let mut h_map: AHashMap<&[String], u32> = AHashMap::new();
        for w in h_words.windows(n) {
            *h_map.entry(w).or_insert(0) += 1;
        }
        let mut r_map: AHashMap<&[String], u32> = AHashMap::new();
        for w in r_words.windows(n) {
            *r_map.entry(w).or_insert(0) += 1;
        }
        let mut matches = 0u32;
        for (k, &hc) in &h_map {
            if let Some(&rc) = r_map.get(k) {
                matches += hc.min(rc);
            }
        }
        let h_tot = (h_words.len() - n + 1) as f64;
        let r_tot = (r_words.len() - n + 1) as f64;
        prec_sum += matches as f64 / h_tot;
        rec_sum += matches as f64 / r_tot;
    }

    if active_orders == 0 {
        return 0.0;
    }
    let avg_p = prec_sum / active_orders as f64;
    let avg_r = rec_sum / active_orders as f64;
    let beta2 = 4.0;
    let denom = beta2 * avg_p + avg_r;
    if denom <= 0.0 {
        0.0
    } else {
        100.0 * (1.0 + beta2) * avg_p * avg_r / denom
    }
}
