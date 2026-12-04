use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

#[inline]
pub fn is_letter_or_mark(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

#[inline]
pub fn is_mark(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

#[inline]
pub fn is_word_char(ch: char) -> bool {
    is_letter_or_mark(ch)
        || matches!(
            get_general_category(ch),
            GeneralCategory::DecimalNumber
                | GeneralCategory::LetterNumber
                | GeneralCategory::OtherNumber
        )
}

#[inline]
pub fn is_digit_char(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

pub fn casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            _ => {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// NFC + casefold + collapse whitespace (matching Python `norm_text`).
pub fn norm_text(text: &str) -> String {
    let nfc: String = text.nfc().collect();
    let folded = casefold(&nfc);
    let mut out = String::with_capacity(folded.len());
    let mut in_space = false;
    for ch in folded.chars() {
        if ch.is_whitespace() {
            if !out.is_empty() && !in_space {
                out.push(' ');
                in_space = true;
            }
        } else {
            out.push(ch);
            in_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Alphabetic/letter+mark word tokens (excludes pure digits and punctuation).
pub fn tokenize_words(text: &str) -> Vec<String> {
    let norm = norm_text(text);
    let mut toks = Vec::new();
    let mut cur = String::new();
    for ch in norm.chars() {
        if is_letter_or_mark(ch) {
            cur.push(ch);
        } else if !cur.is_empty() {
            toks.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    toks
}

#[derive(Debug, Clone)]
pub struct SurfaceToken {
    pub text: String,
    pub folded: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub is_capitalized: bool,
    pub is_all_digits: bool,
}

/// Surface tokens with exact byte offsets into the original text.
pub fn surface_tokens(text: &str) -> Vec<SurfaceToken> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if is_word_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            let slice = &text[s..idx];
            let first_upper = slice.chars().next().is_some_and(|c| c.is_uppercase());
            let all_digits = slice.chars().all(is_digit_char);
            out.push(SurfaceToken {
                text: slice.to_string(),
                folded: norm_text(slice),
                byte_start: s,
                byte_end: idx,
                is_capitalized: first_upper,
                is_all_digits: all_digits,
            });
        }
    }
    if let Some(s) = start {
        let slice = &text[s..];
        let first_upper = slice.chars().next().is_some_and(|c| c.is_uppercase());
        let all_digits = slice.chars().all(is_digit_char);
        out.push(SurfaceToken {
            text: slice.to_string(),
            folded: norm_text(slice),
            byte_start: s,
            byte_end: text.len(),
            is_capitalized: first_upper,
            is_all_digits: all_digits,
        });
    }
    out
}

/// Zero-dependency coarse Unicode script family ID for letter characters (0 = non-letter / common).
#[inline]
pub fn char_script_id(ch: char) -> u8 {
    let cp = ch as u32;
    match cp {
        0x0041..=0x005A | 0x0061..=0x007A | 0x00C0..=0x024F | 0x1E00..=0x1EFF => 1, // Latin
        0x0370..=0x03FF | 0x1F00..=0x1FFF => 2,                                     // Greek
        0x0400..=0x052F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => 3,                   // Cyrillic
        0x0530..=0x058F => 4,                                                       // Armenian
        0x0590..=0x05FF => 5,                                                       // Hebrew
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF => 6,                   // Arabic
        0x0700..=0x074F => 7,                                                       // Syriac
        0x0900..=0x097F => 8,                                                       // Devanagari
        0x0980..=0x09FF => 9,                                                       // Bengali
        0x0A00..=0x0A7F => 10,                                                      // Gurmukhi
        0x0A80..=0x0AFF => 11,                                                      // Gujarati
        0x0B00..=0x0B7F => 12,                                                      // Oriya
        0x0B80..=0x0BFF => 13,                                                      // Tamil
        0x0C00..=0x0C7F => 14,                                                      // Telugu
        0x0C80..=0x0CFF => 15,                                                      // Kannada
        0x0D00..=0x0D7F => 16,                                                      // Malayalam
        0x0E00..=0x0E7F => 17,                                                      // Thai
        0x0E80..=0x0EFF => 18,                                                      // Lao
        0x0F00..=0x0FFF => 19,                                                      // Tibetan
        0x1000..=0x109F => 20,                                                      // Myanmar
        0x10A0..=0x10FF => 21,                                                      // Georgian
        0x1200..=0x137F => 22,                                                      // Ethiopic
        0x1780..=0x17FF => 23,                                                      // Khmer
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF => 24,                  // CJK/Kana
        0xAC00..=0xD7AF | 0x1100..=0x11FF => 25,                                    // Hangul
        0x1900..=0x194F => 26,                                                      // Limbu
        _ => 0,
    }
}

/// Deterministic SplitMix64 RNG for reproducible calibration splits across Rust & WASM.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}
