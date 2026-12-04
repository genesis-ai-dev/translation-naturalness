use ahash::AHashMap;
use std::collections::BTreeMap;
use unicode_normalization::UnicodeNormalization;

use crate::text::{casefold, is_mark, norm_text};

#[inline]
fn char_to_sca(ch: char) -> Option<char> {
    let code = ch as u32;
    match ch {
        // Latin + IPA
        'p' | 'b' | 'ɓ' | 'β' => Some('P'),
        'f' | 'v' | 'ɸ' => Some('F'),
        't' | 'd' | 'ð' | 'đ' | 'ṭ' | 'ḍ' | 'ɖ' | 'ʈ' | 'ɗ' => Some('T'),
        's' | 'z' | 'c' | 'j' | 'š' | 'ž' | 'č' | 'ç' | 'ß' | 'ʃ' | 'ʒ' | 'θ' | 'þ' | 'ʂ'
        | 'ʐ' | 'ɕ' | 'ʑ' => Some('S'),
        'k' | 'g' | 'q' | 'ɡ' | 'ɢ' | 'ɠ' => Some('K'),
        'x' | 'h' | 'ħ' | 'ʕ' | 'ʔ' | '\'' | 'ʼ' | 'ˈ' | 'ɣ' | 'χ' | 'ɦ' => Some('X'),
        'm' | 'ɱ' => Some('M'),
        'n' | 'ñ' | 'ŋ' | 'ɲ' | 'ɳ' | 'ɴ' => Some('N'),
        'r' | 'ɾ' | 'ɽ' | 'ʀ' | 'ř' | 'ɹ' | 'ɻ' => Some('R'),
        'l' | 'ɫ' | 'ɭ' | 'ł' | 'ʎ' | 'ɬ' => Some('L'),
        'w' | 'ʋ' | 'ɰ' => Some('W'),
        'y' | 'ʝ' => Some('Y'),
        'i' | 'e' | 'ɪ' | 'ɛ' | 'æ' | 'ɨ' | 'ı' | 'ø' | 'œ' | 'ʏ' => Some('I'),
        'u' | 'o' | 'ʊ' | 'ɔ' | 'ɵ' | 'ʉ' | 'ɤ' => Some('U'),
        'a' | 'ɑ' | 'ɐ' | 'ə' | 'ʌ' | 'ɒ' => Some('A'),

        // Cyrillic
        'п' | 'б' => Some('P'),
        'ф' | 'в' => Some('F'),
        'т' | 'д' => Some('T'),
        'с' | 'з' | 'ц' | 'ч' | 'ш' | 'щ' | 'ж' => Some('S'),
        'к' | 'г' | 'ґ' => Some('K'),
        'х' | 'ъ' => Some('X'),
        'м' => Some('M'),
        'н' => Some('N'),
        'р' => Some('R'),
        'л' => Some('L'),
        'й' => Some('Y'),
        'и' | 'і' | 'ї' | 'е' | 'є' | 'ы' | 'э' => Some('I'),
        'у' | 'о' | 'ю' | 'ё' => Some('U'),
        'а' | 'я' => Some('A'),

        // Arabic / Kurdish
        'ب' | 'پ' => Some('P'),
        'ف' | 'ڤ' => Some('F'),
        'ت' | 'د' | 'ط' | 'ض' | 'ذ' => Some('T'),
        'ث' | 'ظ' | 'س' | 'ز' | 'ص' | 'ش' | 'ج' | 'چ' | 'ژ' => Some('S'),
        'ك' | 'ک' | 'گ' | 'ق' => Some('K'),
        'خ' | 'ح' | 'ه' | 'ة' | 'ع' | 'غ' | 'ء' | 'أ' | 'إ' => Some('X'),
        'ئ' | 'ي' | 'ی' => Some('Y'),
        'ؤ' | 'و' => Some('W'),
        'م' => Some('M'),
        'ن' => Some('N'),
        'ر' | 'ڕ' => Some('R'),
        'ل' | 'ڵ' => Some('L'),
        'ۆ' | 'ۇ' | '\u{064F}' => Some('U'),
        'ێ' | '\u{0650}' => Some('I'),
        'ى' | 'ا' | 'آ' | '\u{064E}' => Some('A'),

        // Syriac
        'ܒ' | 'ܦ' | 'ܧ' => Some('P'),
        'ܬ' | 'ܕ' | 'ܛ' => Some('T'),
        'ܣ' | 'ܤ' | 'ܙ' | 'ܨ' | 'ܫ' => Some('S'),
        'ܟ' | 'ܓ' | 'ܩ' => Some('K'),
        'ܚ' | 'ܗ' | 'ܥ' | 'ܐ' => Some('X'),
        'ܡ' => Some('M'),
        'ܢ' => Some('N'),
        'ܪ' => Some('R'),
        'ܠ' => Some('L'),
        'ܘ' => Some('W'),
        'ܝ' => Some('Y'),

        _ => {
            // Devanagari (0x0900..0x097F) & Gujarati (0x0A80..0x0AFF) share offset layout
            let indic_off = if (0x0900..=0x097F).contains(&code) {
                Some(code - 0x0900)
            } else if (0x0A80..=0x0AFF).contains(&code) {
                Some(code - 0x0A80)
            } else {
                None
            };
            if let Some(off) = indic_off {
                return match off {
                    0x05 | 0x06 | 0x3E => Some('A'),
                    0x07 | 0x08 | 0x0E..=0x10 | 0x3F | 0x40 | 0x46..=0x48 => Some('I'),
                    0x09 | 0x0A | 0x12..=0x14 | 0x41 | 0x42 | 0x4A..=0x4C => Some('U'),
                    0x0B | 0x43 | 0x30 | 0x31 => Some('R'),
                    0x15..=0x18 => Some('K'),
                    0x19 | 0x1E | 0x23 | 0x28 | 0x29 | 0x01 | 0x02 => Some('N'),
                    0x1A..=0x1D | 0x36..=0x38 => Some('S'),
                    0x1F..=0x22 | 0x24..=0x27 => Some('T'),
                    0x2A..=0x2D => Some('P'),
                    0x2E => Some('M'),
                    0x2F => Some('Y'),
                    0x32..=0x34 => Some('L'),
                    0x35 => Some('W'),
                    0x39 | 0x03 => Some('X'),
                    _ => None,
                };
            }
            if (0x1900..=0x194F).contains(&code) {
                let off = code - 0x1900;
                return match off {
                    0x01..=0x04 => Some('K'),
                    0x05 | 0x0F => Some('N'),
                    0x06..=0x09 | 0x19..=0x1B => Some('S'),
                    0x0B..=0x0E => Some('T'),
                    0x10..=0x13 => Some('P'),
                    0x14 => Some('M'),
                    0x15 => Some('Y'),
                    0x16 => Some('R'),
                    0x17 => Some('L'),
                    0x18 => Some('W'),
                    0x1C => Some('X'),
                    0x20 | 0x27 => Some('A'),
                    0x21 | 0x23 | 0x24 => Some('I'),
                    0x22 | 0x25 | 0x26 | 0x28..=0x2B => Some('U'),
                    _ => Some('N'),
                };
            }
            None
        }
    }
}

/// Convert text in Latin, Cyrillic, Arabic, Syriac, Devanagari, Gujarati, Limbu, or IPA
/// into a coarse articulatory Sound Class stream (absorbs phone-ASR jitter & orthography drift).
pub fn to_sca_stream(text: &str, keep_spaces: bool) -> String {
    let folded = casefold(text);
    let mut out = String::with_capacity(folded.len());
    let mut prev: Option<char> = None;
    for ch in folded.nfd() {
        if ch.is_whitespace() {
            if keep_spaces && prev != Some(' ') && !out.is_empty() {
                out.push(' ');
                prev = Some(' ');
            }
            continue;
        }
        if let Some(cls) = char_to_sca(ch) {
            if prev != Some(cls) {
                out.push(cls);
                prev = Some(cls);
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn stripped_graphemes(text: &str) -> Vec<char> {
    norm_text(text)
        .nfd()
        .filter(|&c| c.is_alphanumeric() && !is_mark(c))
        .collect()
}

/// Learn a fast monotonic character-to-IPA projection from ~20-50 read-aloud lines aligned
/// with a universal phone recognizer's (e.g. POWSM / Allosaurus) noisy IPA output.
pub fn learn_calibrated_g2p(
    written_lines: &[&str],
    asr_ipa_lines: &[&str],
) -> BTreeMap<String, String> {
    let mut cooc: AHashMap<char, AHashMap<char, f64>> = AHashMap::new();
    for (w_txt, ipa_txt) in written_lines.iter().zip(asr_ipa_lines.iter()) {
        let w = stripped_graphemes(w_txt);
        let ipa: Vec<char> = ipa_txt
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        if w.is_empty() || ipa.is_empty() {
            continue;
        }
        let lw = w.len() as f64;
        let li = ipa.len() as f64;
        for (i, &ch) in w.iter().enumerate() {
            let center = (((i as f64 + 0.5) * li / lw) - 0.5).round() as isize;
            let entry = cooc.entry(ch).or_default();
            for off in -1isize..=1 {
                let j = center + off;
                if j >= 0 && (j as usize) < ipa.len() {
                    let weight = if off == 0 { 2.0 } else { 0.5 };
                    *entry.entry(ipa[j as usize]).or_insert(0.0) += weight;
                }
            }
        }
    }

    let mut map = BTreeMap::new();
    for (ch, counts) in cooc {
        if let Some((&best_ph, _)) = counts
            .iter()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| b.0.cmp(a.0)))
        {
            map.insert(ch.to_string(), best_ph.to_string());
        }
    }
    map
}

/// Project written text into a phone recognizer's IPA dialect using a calibrated G2P map.
pub fn apply_g2p(text: &str, g2p: &BTreeMap<String, String>) -> String {
    let chars = stripped_graphemes(text);
    let mut out = String::with_capacity(chars.len());
    let mut prev = String::new();
    let mut key_buf = String::with_capacity(4);
    for ch in chars {
        key_buf.clear();
        key_buf.push(ch);
        if let Some(ph) = g2p.get(&key_buf) {
            if !ph.is_empty() && *ph != prev {
                out.push_str(ph);
                prev.clear();
                prev.push_str(ph);
            }
        }
    }
    out
}
