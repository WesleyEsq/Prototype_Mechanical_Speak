//! Multilingual text normalization and G2P (`REQ-01`, `NFR-05`).
//!
//! Converts UTF-8 text in English (`en`, primary), Japanese (`ja`), or Spanish (`es`)
//! into a flat `Vec<G2pToken>` over the shared 56-phone X-SAMPA inventory.

use crate::error::EngineError;
use crate::model::{Language, PhoneId, PhoneManner};

/// Lexical stress level attached to vowel/syllable nuclei (`en`, `es`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stress {
    Unstressed,
    Secondary,
    Primary,
}

/// Prosodic boundary following a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    None,
    Word,
    Clause,
    Statement,
    Exclamation,
    Question,
}

/// Linguistic phone token produced by G2P and consumed by `prosody::plan_prosody`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct G2pToken {
    pub phone: PhoneId,
    pub stress: Stress,
    /// Japanese mora pitch accent (`Some(true)` = High, `Some(false)` = Low).
    pub pitch_high: Option<bool>,
    /// Duration scale in hundredths (`100` = 1.0x, `185` = 1.85x long vowel).
    pub dur_scale_x100: u16,
    pub boundary_after: Boundary,
}

/// Normalize UTF-8 text and convert it into timed-ready `G2pToken`s (`REQ-01`).
pub fn text_to_tokens(text: &str, lang: Language) -> Result<Vec<G2pToken>, EngineError> {
    if text.len() > 16_384 {
        return Err(EngineError::InvalidParam(
            "input text exceeds 16384 UTF-8 bytes".to_owned(),
        ));
    }

    let normalized = normalize_text(text, lang);
    let tokens = match lang {
        Language::En => g2p_english(&normalized),
        Language::Ja => g2p_japanese(&normalized),
        Language::Es => g2p_spanish(&normalized),
    };

    if tokens.is_empty() {
        return Err(EngineError::InvalidParam(
            "input text produced no speakable phonemes".to_owned(),
        ));
    }
    Ok(tokens)
}

fn push_phone(out: &mut Vec<G2pToken>, sym: &str, stress: Stress) {
    if let Some(phone) = PhoneId::from_symbol(sym) {
        out.push(G2pToken {
            phone,
            stress,
            pitch_high: None,
            dur_scale_x100: 100,
            boundary_after: Boundary::None,
        });
    }
}

fn is_vowel_phone(phone: PhoneId) -> bool {
    matches!(phone.manner(), PhoneManner::Vowel | PhoneManner::Diphthong)
}

fn set_boundary(out: &mut [G2pToken], boundary: Boundary) {
    if let Some(last) = out.last_mut() {
        if boundary_rank(boundary) >= boundary_rank(last.boundary_after) {
            last.boundary_after = boundary;
        }
    }
}

const fn boundary_rank(b: Boundary) -> u8 {
    match b {
        Boundary::None => 0,
        Boundary::Word => 1,
        Boundary::Clause => 2,
        Boundary::Statement => 3,
        Boundary::Exclamation => 4,
        Boundary::Question => 5,
    }
}

// ---------------------------------------------------------------------------
// Text Normalization (punctuation, fullwidth digits, integers 0..=9999)
// ---------------------------------------------------------------------------

fn normalize_text(raw: &str, lang: Language) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '。' | '…' => cleaned.push('.'),
            '、' | '・' => cleaned.push(','),
            '？' => cleaned.push('?'),
            '！' => cleaned.push('!'),
            '　' | '\t' | '\n' | '\r' => cleaned.push(' '),
            '’' | '‘' => cleaned.push('\''),
            '–' | '—' => cleaned.push(','),
            '０'..='９' => {
                let d = (ch as u32 - '０' as u32) as u8;
                cleaned.push((b'0' + d) as char);
            }
            c if c.is_control() => {}
            c => cleaned.push(c),
        }
    }

    // Expand integer runs into spoken words in the active language.
    let mut out = String::with_capacity(cleaned.len() + 16);
    let chars: Vec<char> = cleaned.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let num_str: String = chars[start..i].iter().collect();
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            expand_number(&num_str, lang, &mut out);
            out.push(' ');
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn expand_number(digits: &str, lang: Language, out: &mut String) {
    if let Ok(n) = digits.parse::<u32>() {
        if n <= 9_999 {
            match lang {
                Language::En => number_en(n, out),
                Language::Es => number_es(n, out),
                Language::Ja => number_ja(n, out),
            }
            return;
        }
    }
    // Fallback for very long numbers: read digit by digit.
    for (idx, ch) in digits.chars().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let d = ch.to_digit(10).unwrap_or(0);
        match lang {
            Language::En => number_en(d, out),
            Language::Es => number_es(d, out),
            Language::Ja => number_ja(d, out),
        }
    }
}

fn number_en(n: u32, out: &mut String) {
    const ONES: [&str; 20] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if n < 20 {
        out.push_str(ONES[n as usize]);
        return;
    }
    if n < 100 {
        out.push_str(TENS[(n / 10) as usize]);
        if n % 10 != 0 {
            out.push(' ');
            out.push_str(ONES[(n % 10) as usize]);
        }
        return;
    }
    if n < 1_000 {
        out.push_str(ONES[(n / 100) as usize]);
        out.push_str(" hundred");
        if n % 100 != 0 {
            out.push(' ');
            number_en(n % 100, out);
        }
        return;
    }
    number_en(n / 1_000, out);
    out.push_str(" thousand");
    if n % 1_000 != 0 {
        out.push(' ');
        number_en(n % 1_000, out);
    }
}

fn number_es(n: u32, out: &mut String) {
    const ONES: [&str; 30] = [
        "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez",
        "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho",
        "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro",
        "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve",
    ];
    const TENS: [&str; 10] = [
        "", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa",
    ];
    const HUNDREDS: [&str; 10] = [
        "", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos",
        "setecientos", "ochocientos", "novecientos",
    ];
    if n < 30 {
        out.push_str(ONES[n as usize]);
        return;
    }
    if n < 100 {
        out.push_str(TENS[(n / 10) as usize]);
        if n % 10 != 0 {
            out.push_str(" y ");
            out.push_str(ONES[(n % 10) as usize]);
        }
        return;
    }
    if n == 100 {
        out.push_str("cien");
        return;
    }
    if n < 1_000 {
        out.push_str(HUNDREDS[(n / 100) as usize]);
        if n % 100 != 0 {
            out.push(' ');
            number_es(n % 100, out);
        }
        return;
    }
    if n / 1_000 == 1 {
        out.push_str("mil");
    } else {
        number_es(n / 1_000, out);
        out.push_str(" mil");
    }
    if n % 1_000 != 0 {
        out.push(' ');
        number_es(n % 1_000, out);
    }
}

fn number_ja(n: u32, out: &mut String) {
    const DIG: [&str; 10] = [
        "ぜろ", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう",
    ];
    if n < 10 {
        out.push_str(DIG[n as usize]);
        return;
    }
    let th = n / 1_000;
    let hu = (n / 100) % 10;
    let te = (n / 10) % 10;
    let on = n % 10;
    if th > 0 {
        match th {
            1 => out.push_str("せん"),
            3 => out.push_str("さんぜん"),
            8 => out.push_str("はっせん"),
            _ => {
                out.push_str(DIG[th as usize]);
                out.push_str("せん");
            }
        }
    }
    if hu > 0 {
        match hu {
            1 => out.push_str("ひゃく"),
            3 => out.push_str("さんびゃく"),
            6 => out.push_str("ろっぴゃく"),
            8 => out.push_str("はっぴゃく"),
            _ => {
                out.push_str(DIG[hu as usize]);
                out.push_str("ひゃく");
            }
        }
    }
    if te > 0 {
        if te > 1 {
            out.push_str(DIG[te as usize]);
        }
        out.push_str("じゅう");
    }
    if on > 0 {
        out.push_str(DIG[on as usize]);
    }
}

// ---------------------------------------------------------------------------
// Spanish (`es`) G2P
// ---------------------------------------------------------------------------

fn g2p_spanish(text: &str) -> Vec<G2pToken> {
    let mut out = Vec::new();
    let mut word = String::new();

    for ch in text.chars() {
        if ch.is_alphabetic() {
            for lc in ch.to_lowercase() {
                word.push(lc);
            }
        } else {
            if !word.is_empty() {
                spanish_word(&word, &mut out);
                set_boundary(&mut out, Boundary::Word);
                word.clear();
            }
            match ch {
                ',' | ';' | ':' => set_boundary(&mut out, Boundary::Clause),
                '.' => set_boundary(&mut out, Boundary::Statement),
                '!' => set_boundary(&mut out, Boundary::Exclamation),
                '?' => set_boundary(&mut out, Boundary::Question),
                _ => {}
            }
        }
    }
    if !word.is_empty() {
        spanish_word(&word, &mut out);
    }
    out
}

fn spanish_word(word: &str, out: &mut Vec<G2pToken>) {
    let chars: Vec<char> = word.chars().collect();
    if chars.is_empty() {
        return;
    }
    let start_idx = out.len();

    // Track emitted vowel positions and explicit accent stress index.
    let mut vowel_positions: Vec<usize> = Vec::new();
    let mut accented_vowel_pos: Option<usize> = None;

    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };

        match c {
            'a' | 'á' => {
                if c == 'á' {
                    accented_vowel_pos = Some(out.len());
                }
                vowel_positions.push(out.len());
                push_phone(out, "a", Stress::Unstressed);
            }
            'e' | 'é' => {
                if c == 'é' {
                    accented_vowel_pos = Some(out.len());
                }
                vowel_positions.push(out.len());
                push_phone(out, "e", Stress::Unstressed);
            }
            'i' | 'í' => {
                let strong_neighbor = matches!(next, Some('a' | 'e' | 'o' | 'á' | 'é' | 'ó'))
                    || matches!(prev, Some('a' | 'e' | 'o' | 'á' | 'é' | 'ó'));
                if c == 'i' && strong_neighbor && next.is_some() {
                    push_phone(out, "j", Stress::Unstressed);
                } else {
                    if c == 'í' {
                        accented_vowel_pos = Some(out.len());
                    }
                    vowel_positions.push(out.len());
                    push_phone(out, "i", Stress::Unstressed);
                }
            }
            'o' | 'ó' => {
                if c == 'ó' {
                    accented_vowel_pos = Some(out.len());
                }
                vowel_positions.push(out.len());
                push_phone(out, "o", Stress::Unstressed);
            }
            'u' | 'ú' | 'ü' => {
                let strong_next = matches!(next, Some('a' | 'e' | 'o' | 'á' | 'é' | 'ó'));
                if (c == 'u' || c == 'ü') && strong_next {
                    push_phone(out, "w", Stress::Unstressed);
                } else {
                    if c == 'ú' {
                        accented_vowel_pos = Some(out.len());
                    }
                    vowel_positions.push(out.len());
                    push_phone(out, "u", Stress::Unstressed);
                }
            }
            'c' => {
                if next == Some('h') {
                    push_phone(out, "tS", Stress::Unstressed);
                    i += 1;
                } else if matches!(next, Some('e' | 'i' | 'é' | 'í')) {
                    push_phone(out, "s", Stress::Unstressed);
                } else {
                    push_phone(out, "k", Stress::Unstressed);
                }
            }
            'q' => {
                push_phone(out, "k", Stress::Unstressed);
                if next == Some('u') {
                    i += 1;
                }
            }
            'g' => {
                if matches!(next, Some('e' | 'i' | 'é' | 'í')) {
                    push_phone(out, "x", Stress::Unstressed);
                } else if next == Some('u')
                    && matches!(chars.get(i + 2), Some('e' | 'i' | 'é' | 'í'))
                {
                    push_phone(out, "g", Stress::Unstressed);
                    i += 1; // silent 'u' in gue/gui
                } else {
                    push_phone(out, "g", Stress::Unstressed);
                }
            }
            'l' => {
                if next == Some('l') {
                    push_phone(out, "j", Stress::Unstressed);
                    i += 1;
                } else {
                    push_phone(out, "l", Stress::Unstressed);
                }
            }
            'r' => {
                if next == Some('r') {
                    push_phone(out, "rr", Stress::Unstressed);
                    i += 1;
                } else if i == 0 || matches!(prev, Some('n' | 'l' | 's')) {
                    push_phone(out, "rr", Stress::Unstressed);
                } else {
                    push_phone(out, "4", Stress::Unstressed);
                }
            }
            'ñ' => push_phone(out, "J", Stress::Unstressed),
            'j' => push_phone(out, "x", Stress::Unstressed),
            'h' => {} // silent except in 'ch'
            'v' | 'b' => push_phone(out, "b", Stress::Unstressed),
            'z' | 's' => push_phone(out, "s", Stress::Unstressed),
            'x' => {
                push_phone(out, "k", Stress::Unstressed);
                push_phone(out, "s", Stress::Unstressed);
            }
            'y' => {
                if chars.len() == 1 || i + 1 == chars.len() {
                    vowel_positions.push(out.len());
                    push_phone(out, "i", Stress::Unstressed);
                } else {
                    push_phone(out, "j", Stress::Unstressed);
                }
            }
            'p' => push_phone(out, "p", Stress::Unstressed),
            't' => push_phone(out, "t", Stress::Unstressed),
            'd' => push_phone(out, "d", Stress::Unstressed),
            'k' => push_phone(out, "k", Stress::Unstressed),
            'f' => push_phone(out, "f", Stress::Unstressed),
            'm' => push_phone(out, "m", Stress::Unstressed),
            'n' => push_phone(out, "n", Stress::Unstressed),
            'w' => push_phone(out, "w", Stress::Unstressed),
            _ => {}
        }
        i += 1;
    }

    if out.len() == start_idx || vowel_positions.is_empty() {
        return;
    }

    // De-stress common unstressed Spanish function clitics so content words stand out clearly.
    let is_es_clitic = accented_vowel_pos.is_none()
        && matches!(
            word,
            "el" | "la"
                | "los"
                | "las"
                | "un"
                | "una"
                | "unos"
                | "unas"
                | "de"
                | "del"
                | "al"
                | "en"
                | "con"
                | "sin"
                | "por"
                | "para"
                | "que"
                | "se"
                | "me"
                | "te"
                | "le"
                | "lo"
                | "les"
                | "nos"
                | "su"
                | "sus"
                | "tu"
                | "tus"
                | "mi"
                | "mis"
                | "y"
                | "e"
                | "o"
                | "u"
                | "a"
        );
    if is_es_clitic {
        return;
    }

    // Apply Spanish lexical stress rule: written accent > penultimate (vowel/n/s) > final.
    let stress_pos = if let Some(pos) = accented_vowel_pos {
        pos
    } else if vowel_positions.len() == 1 {
        vowel_positions[0]
    } else {
        let last_ch = chars[chars.len() - 1];
        let ends_vns = matches!(last_ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'n' | 's');
        if ends_vns {
            vowel_positions[vowel_positions.len() - 2]
        } else {
            vowel_positions[vowel_positions.len() - 1]
        }
    };
    out[stress_pos].stress = Stress::Primary;
}

// ---------------------------------------------------------------------------
// Japanese (`ja`) G2P — Hiragana, Katakana, and Romaji mora tokenizer
// ---------------------------------------------------------------------------

fn g2p_japanese(text: &str) -> Vec<G2pToken> {
    let mut out = Vec::new();
    let mut chunk = String::new();

    for ch in text.chars() {
        let is_kana = ('\u{3040}'..='\u{309F}').contains(&ch)
            || ('\u{30A0}'..='\u{30FF}').contains(&ch)
            || ch == 'ー';
        if is_kana || ch.is_ascii_alphabetic() {
            // Normalize Katakana to Hiragana uniformly (preserve 'ー').
            if ('\u{30A1}'..='\u{30F6}').contains(&ch) {
                if let Some(hira) = char::from_u32(ch as u32 - 0x60) {
                    chunk.push(hira);
                }
            } else {
                chunk.push(ch.to_ascii_lowercase());
            }
        } else {
            if !chunk.is_empty() {
                japanese_chunk(&chunk, &mut out);
                set_boundary(&mut out, Boundary::Word);
                chunk.clear();
            }
            match ch {
                ',' | ';' | ':' => set_boundary(&mut out, Boundary::Clause),
                '.' => set_boundary(&mut out, Boundary::Statement),
                '!' => set_boundary(&mut out, Boundary::Exclamation),
                '?' => set_boundary(&mut out, Boundary::Question),
                _ => {}
            }
        }
    }
    if !chunk.is_empty() {
        japanese_chunk(&chunk, &mut out);
    }
    out
}

fn japanese_chunk(chunk: &str, out: &mut Vec<G2pToken>) {
    let start_idx = out.len();
    // Greeting/topic particle override for common kana words ending in は -> わ.
    let owned_fixed;
    let src = if chunk == "こんにちは" {
        owned_fixed = "こんにちわ".to_owned();
        owned_fixed.as_str()
    } else if chunk == "こんばんは" {
        owned_fixed = "こんばんわ".to_owned();
        owned_fixed.as_str()
    } else {
        chunk
    };

    let chars: Vec<char> = src.chars().collect();
    let mut mora_ranges: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        let m_start = out.len();
        let c = chars[i];

        if c.is_ascii_alphabetic() {
            i += consume_romaji_mora(&chars[i..], out);
        } else if c == 'ー' {
            // Chōonpu: stretch preceding vowel.
            if let Some(last) = out.last_mut() {
                if is_vowel_phone(last.phone) {
                    last.dur_scale_x100 = 185;
                }
            }
            i += 1;
        } else if c == 'っ' {
            push_phone(out, "Q", Stress::Unstressed);
            i += 1;
        } else if c == 'ん' {
            push_phone(out, "N\\", Stress::Unstressed);
            i += 1;
        } else {
            let next = chars.get(i + 1).copied();
            if let Some(digraph) = match_kana_digraph(c, next) {
                for sym in digraph {
                    push_phone(out, sym, Stress::Unstressed);
                }
                i += 2;
            } else if let Some(single) = match_kana_single(c) {
                for sym in single {
                    push_phone(out, sym, Stress::Unstressed);
                }
                i += 1;
            } else {
                i += 1;
            }
        }

        if out.len() > m_start {
            mora_ranges.push((m_start, out.len()));
        }
    }

    // Assign standard Japanese L-H-H-... pitch accent contour per word/chunk.
    for (m_idx, &(s, e)) in mora_ranges.iter().enumerate() {
        let high = if mora_ranges.len() <= 1 {
            true
        } else {
            m_idx >= 1
        };
        for tok in &mut out[s..e] {
            tok.pitch_high = Some(high);
        }
    }

    // Merge consecutive identical vowels inside a kana chunk (e.g. おう -> long o).
    if out.len() > start_idx + 1 {
        let mut idx = start_idx + 1;
        while idx < out.len() {
            if out[idx].phone == out[idx - 1].phone && is_vowel_phone(out[idx].phone) {
                out[idx - 1].dur_scale_x100 = 180;
                let b = out[idx].boundary_after;
                out.remove(idx);
                if boundary_rank(b) > boundary_rank(out[idx - 1].boundary_after) {
                    out[idx - 1].boundary_after = b;
                }
            } else {
                idx += 1;
            }
        }
    }
}

fn match_kana_digraph(c: char, next: Option<char>) -> Option<&'static [&'static str]> {
    let y = next?;
    let v = match y {
        'ゃ' => "a",
        'ゅ' => "M",
        'ょ' => "o",
        _ => return None,
    };
    Some(match (c, v) {
        ('し', "a") => &["S", "a"],
        ('し', "M") => &["S", "M"],
        ('し', "o") => &["S", "o"],
        ('ち', "a") => &["tS", "a"],
        ('ち', "M") => &["tS", "M"],
        ('ち', "o") => &["tS", "o"],
        ('じ' | 'ぢ', "a") => &["dZ", "a"],
        ('じ' | 'ぢ', "M") => &["dZ", "M"],
        ('じ' | 'ぢ', "o") => &["dZ", "o"],
        ('に', "a") => &["J", "a"],
        ('に', "M") => &["J", "M"],
        ('に', "o") => &["J", "o"],
        ('ひ', "a") => &["C", "a"],
        ('ひ', "M") => &["C", "M"],
        ('ひ', "o") => &["C", "o"],
        ('き', "a") => &["k", "j", "a"],
        ('き', "M") => &["k", "j", "M"],
        ('き', "o") => &["k", "j", "o"],
        ('ぎ', "a") => &["g", "j", "a"],
        ('ぎ', "M") => &["g", "j", "M"],
        ('ぎ', "o") => &["g", "j", "o"],
        ('み', "a") => &["m", "j", "a"],
        ('み', "M") => &["m", "j", "M"],
        ('み', "o") => &["m", "j", "o"],
        ('り', "a") => &["4", "j", "a"],
        ('り', "M") => &["4", "j", "M"],
        ('り', "o") => &["4", "j", "o"],
        ('び', "a") => &["b", "j", "a"],
        ('び', "M") => &["b", "j", "M"],
        ('び', "o") => &["b", "j", "o"],
        ('ぴ', "a") => &["p", "j", "a"],
        ('ぴ', "M") => &["p", "j", "M"],
        ('ぴ', "o") => &["p", "j", "o"],
        _ => return None,
    })
}

fn match_kana_single(c: char) -> Option<&'static [&'static str]> {
    Some(match c {
        'あ' | 'ぁ' => &["a"],
        'い' | 'ぃ' => &["i"],
        'う' | 'ぅ' => &["M"],
        'え' | 'ぇ' => &["e"],
        'お' | 'ぉ' => &["o"],
        'か' => &["k", "a"],
        'き' => &["k", "i"],
        'く' => &["k", "M"],
        'け' => &["k", "e"],
        'こ' => &["k", "o"],
        'が' => &["g", "a"],
        'ぎ' => &["g", "i"],
        'ぐ' => &["g", "M"],
        'げ' => &["g", "e"],
        'ご' => &["g", "o"],
        'さ' => &["s", "a"],
        'し' => &["S", "i"],
        'す' => &["s", "M"],
        'せ' => &["s", "e"],
        'そ' => &["s", "o"],
        'ざ' => &["z", "a"],
        'じ' | 'ぢ' => &["dZ", "i"],
        'ず' | 'づ' => &["dz", "M"],
        'ぜ' => &["z", "e"],
        'ぞ' => &["z", "o"],
        'た' => &["t", "a"],
        'ち' => &["tS", "i"],
        'つ' => &["ts", "M"],
        'て' => &["t", "e"],
        'と' => &["t", "o"],
        'だ' => &["d", "a"],
        'で' => &["d", "e"],
        'ど' => &["d", "o"],
        'な' => &["n", "a"],
        'に' => &["n", "i"],
        'ぬ' => &["n", "M"],
        'ね' => &["n", "e"],
        'の' => &["n", "o"],
        'は' => &["h", "a"],
        'ひ' => &["C", "i"],
        'ふ' => &["p\\", "M"],
        'へ' => &["h", "e"],
        'ほ' => &["h", "o"],
        'ば' => &["b", "a"],
        'び' => &["b", "i"],
        'ぶ' => &["b", "M"],
        'べ' => &["b", "e"],
        'ぼ' => &["b", "o"],
        'ぱ' => &["p", "a"],
        'ぴ' => &["p", "i"],
        'ぷ' => &["p", "M"],
        'ぺ' => &["p", "e"],
        'ぽ' => &["p", "o"],
        'ま' => &["m", "a"],
        'み' => &["m", "i"],
        'む' => &["m", "M"],
        'め' => &["m", "e"],
        'も' => &["m", "o"],
        'や' | 'ゃ' => &["j", "a"],
        'ゆ' | 'ゅ' => &["j", "M"],
        'よ' | 'ょ' => &["j", "o"],
        'ら' => &["4", "a"],
        'り' => &["4", "i"],
        'る' => &["4", "M"],
        'れ' => &["4", "e"],
        'ろ' => &["4", "o"],
        'わ' | 'ゎ' => &["w", "a"],
        'を' => &["o"],
        'ゔ' => &["b", "M"],
        _ => return None,
    })
}

fn romaji_vowel(c: char) -> Option<&'static str> {
    match c {
        'a' => Some("a"),
        'i' => Some("i"),
        'u' => Some("M"),
        'e' => Some("e"),
        'o' => Some("o"),
        _ => None,
    }
}

fn consume_romaji_mora(s: &[char], out: &mut Vec<G2pToken>) -> usize {
    let c0 = s[0];
    let c1 = s.get(1).copied();
    let c2 = s.get(2).copied();

    // Standalone vowel.
    if let Some(v) = romaji_vowel(c0) {
        push_phone(out, v, Stress::Unstressed);
        return 1;
    }

    // Moraic 'n' before consonant (not vowel/'y') or end of word.
    if c0 == 'n' {
        match c1 {
            None => {
                push_phone(out, "N\\", Stress::Unstressed);
                return 1;
            }
            Some(x) if romaji_vowel(x).is_none() && x != 'y' => {
                push_phone(out, "N\\", Stress::Unstressed);
                return 1;
            }
            _ => {}
        }
    }

    // Geminate consonant (kk, tt, pp, ss, cc) -> sokuon Q.
    if let Some(x) = c1 {
        if x == c0 && matches!(c0, 'k' | 't' | 'p' | 's' | 'c' | 'g' | 'b' | 'd') {
            push_phone(out, "Q", Stress::Unstressed);
            return 1;
        }
    }

    // 3-char Hepburn morae (shi, chi, tsu, sha/shu/sho, cha/chu/cho, kya/gya/...).
    if let (Some(x), Some(y)) = (c1, c2) {
        if let Some(v) = romaji_vowel(y) {
            match (c0, x) {
                ('s', 'h') => {
                    push_phone(out, "S", Stress::Unstressed);
                    push_phone(out, v, Stress::Unstressed);
                    return 3;
                }
                ('c', 'h') => {
                    push_phone(out, "tS", Stress::Unstressed);
                    push_phone(out, v, Stress::Unstressed);
                    return 3;
                }
                ('t', 's') => {
                    push_phone(out, "ts", Stress::Unstressed);
                    push_phone(out, v, Stress::Unstressed);
                    return 3;
                }
                ('n', 'y') => {
                    push_phone(out, "J", Stress::Unstressed);
                    push_phone(out, v, Stress::Unstressed);
                    return 3;
                }
                ('h', 'y') => {
                    push_phone(out, "C", Stress::Unstressed);
                    push_phone(out, v, Stress::Unstressed);
                    return 3;
                }
                (cons, 'y') => {
                    let mapped = match cons {
                        'k' => Some("k"),
                        'g' => Some("g"),
                        'm' => Some("m"),
                        'r' => Some("4"),
                        'b' => Some("b"),
                        'p' => Some("p"),
                        _ => None,
                    };
                    if let Some(cm) = mapped {
                        push_phone(out, cm, Stress::Unstressed);
                        push_phone(out, "j", Stress::Unstressed);
                        push_phone(out, v, Stress::Unstressed);
                        return 3;
                    }
                }
                _ => {}
            }
        }
    }

    // 2-char CV morae.
    if let Some(x) = c1 {
        if let Some(v) = romaji_vowel(x) {
            let cons = match (c0, x) {
                ('h', 'i') => "C",
                ('f', _) => "p\\",
                ('j', _) => "dZ",
                ('r', _) => "4",
                ('k' | 'c', _) => "k",
                ('g', _) => "g",
                ('s', _) => "s",
                ('z', _) => "z",
                ('t', _) => "t",
                ('d', _) => "d",
                ('n', _) => "n",
                ('h', _) => "h",
                ('b' | 'v', _) => "b",
                ('p', _) => "p",
                ('m', _) => "m",
                ('y', _) => "j",
                ('w', _) => "w",
                _ => "",
            };
            if !cons.is_empty() {
                push_phone(out, cons, Stress::Unstressed);
            }
            push_phone(out, v, Stress::Unstressed);
            return 2;
        }
    }

    1
}

// ---------------------------------------------------------------------------
// English (`en`, Primary) — Compact Embedded Lexicon + Deterministic LTS Fallback
// ---------------------------------------------------------------------------

fn g2p_english(text: &str) -> Vec<G2pToken> {
    let mut out = Vec::new();
    let mut word = String::new();

    for ch in text.chars() {
        if ch.is_ascii_alphabetic() || (ch == '\'' && !word.is_empty()) {
            word.push(ch.to_ascii_lowercase());
        } else {
            if !word.is_empty() {
                let clean = word.trim_matches('\'');
                if !clean.is_empty() {
                    english_word(clean, &mut out);
                    set_boundary(&mut out, Boundary::Word);
                }
                word.clear();
            }
            match ch {
                ',' | ';' | ':' => set_boundary(&mut out, Boundary::Clause),
                '.' => set_boundary(&mut out, Boundary::Statement),
                '!' => set_boundary(&mut out, Boundary::Exclamation),
                '?' => set_boundary(&mut out, Boundary::Question),
                _ => {}
            }
        }
    }
    if !word.is_empty() {
        let clean = word.trim_matches('\'');
        if !clean.is_empty() {
            english_word(clean, &mut out);
        }
    }
    out
}

fn english_word(word: &str, out: &mut Vec<G2pToken>) {
    let start_idx = out.len();
    english_word_inner(word, out);

    // De-stress common English function clitics so content words carry phrase rhythm.
    if is_en_clitic(word) {
        for tok in &mut out[start_idx..] {
            tok.stress = Stress::Unstressed;
        }
    }
}

fn is_en_clitic(word: &str) -> bool {
    matches!(
        word,
        "the"
            | "a"
            | "an"
            | "of"
            | "to"
            | "in"
            | "on"
            | "at"
            | "for"
            | "by"
            | "with"
            | "from"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "your"
            | "my"
            | "our"
            | "its"
            | "his"
            | "her"
            | "their"
            | "and"
            | "or"
            | "as"
            | "that"
    )
}

fn english_word_inner(word: &str, out: &mut Vec<G2pToken>) {
    // 1. Direct lookup in compact embedded CMUdict (`MSCM` v1, 124k+ words, zero allocs).
    if let Some(packed) = lookup_en_cmudict(word) {
        emit_packed_phones(packed, out);
        return;
    }

    // 2. Simple inflectional suffix stripping against lexicon (-s, -es, -ed, -ing, -ly).
    if let Some(stem) = word.strip_suffix("ing") {
        if let Some(packed) = lookup_en_cmudict(stem) {
            emit_packed_phones(packed, out);
            push_phone(out, "I", Stress::Unstressed);
            push_phone(out, "N", Stress::Unstressed);
            return;
        }
        let stem_e = format!("{stem}e");
        if let Some(packed) = lookup_en_cmudict(&stem_e) {
            emit_packed_phones(packed, out);
            push_phone(out, "I", Stress::Unstressed);
            push_phone(out, "N", Stress::Unstressed);
            return;
        }
    }
    if let Some(stem) = word.strip_suffix("ly") {
        if let Some(packed) = lookup_en_cmudict(stem) {
            emit_packed_phones(packed, out);
            push_phone(out, "l", Stress::Unstressed);
            push_phone(out, "i", Stress::Unstressed);
            return;
        }
    }
    if let Some(stem) = word.strip_suffix("ed") {
        if let Some(packed) = lookup_en_cmudict(stem) {
            emit_packed_phones(packed, out);
            push_phone(out, "d", Stress::Unstressed);
            return;
        }
        let stem_e = format!("{stem}e");
        if let Some(packed) = lookup_en_cmudict(&stem_e) {
            emit_packed_phones(packed, out);
            push_phone(out, "d", Stress::Unstressed);
            return;
        }
    }
    if let Some(stem) = word.strip_suffix('s') {
        if let Some(packed) = lookup_en_cmudict(stem) {
            emit_packed_phones(packed, out);
            let last_sym = out.last().map(|t| t.phone.as_symbol()).unwrap_or("");
            let plural = if matches!(last_sym, "p" | "t" | "k" | "f" | "T") {
                "s"
            } else {
                "z"
            };
            push_phone(out, plural, Stress::Unstressed);
            return;
        }
    }

    // 3. Deterministic letter-to-sound (LTS) fallback for true OOV words.
    english_lts_fallback(word, out);
}

fn emit_packed_phones(packed: &[u8], out: &mut Vec<G2pToken>) {
    for &b in packed {
        let pid = b & 0x3F;
        let stress = match b >> 6 {
            1 => Stress::Primary,
            2 => Stress::Secondary,
            _ => Stress::Unstressed,
        };
        if let Some(phone) = PhoneId::from_raw(pid) {
            out.push(G2pToken {
                phone,
                stress,
                pitch_high: None,
                dur_scale_x100: 100,
                boundary_after: Boundary::None,
            });
        }
    }
}

fn english_lts_fallback(word: &str, out: &mut Vec<G2pToken>) {
    let bytes = word.as_bytes();
    let n = bytes.len();
    let start_idx = out.len();
    let mut i = 0;

    let is_en_vowel = |b: u8| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');

    while i < n {
        let rem = &bytes[i..];

        // Common multi-letter English patterns.
        if rem.starts_with(b"tion") {
            push_phone(out, "S", Stress::Unstressed);
            push_phone(out, "@", Stress::Unstressed);
            push_phone(out, "n", Stress::Unstressed);
            i += 4;
            continue;
        }
        if rem.starts_with(b"sion") {
            push_phone(out, "Z", Stress::Unstressed);
            push_phone(out, "@", Stress::Unstressed);
            push_phone(out, "n", Stress::Unstressed);
            i += 4;
            continue;
        }
        if rem.starts_with(b"tch") {
            push_phone(out, "tS", Stress::Unstressed);
            i += 3;
            continue;
        }
        if rem.starts_with(b"dge") {
            push_phone(out, "dZ", Stress::Unstressed);
            i += 3;
            continue;
        }
        if rem.starts_with(b"igh") {
            push_phone(out, "aI", Stress::Unstressed);
            i += 3;
            continue;
        }
        if rem.starts_with(b"sh") {
            push_phone(out, "S", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"ch") {
            push_phone(out, "tS", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"th") {
            push_phone(out, "T", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"ph") {
            push_phone(out, "f", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"wh") {
            push_phone(out, "w", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"ck") {
            push_phone(out, "k", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"ng") {
            push_phone(out, "N", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"qu") {
            push_phone(out, "k", Stress::Unstressed);
            push_phone(out, "w", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"ee") || rem.starts_with(b"ea") {
            push_phone(out, "i", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"oo") {
            push_phone(out, "u", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"ai") || rem.starts_with(b"ay") {
            push_phone(out, "eI", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"oa") || rem.starts_with(b"ow") {
            push_phone(out, "oU", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"oi") || rem.starts_with(b"oy") {
            push_phone(out, "OI", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"ou") {
            push_phone(out, "aU", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"ar") {
            push_phone(out, "A", Stress::Unstressed);
            push_phone(out, "r\\", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"or") {
            push_phone(out, "O", Stress::Unstressed);
            push_phone(out, "r\\", Stress::Unstressed);
            i += 2;
            continue;
        }
        if rem.starts_with(b"er") || rem.starts_with(b"ir") || rem.starts_with(b"ur") {
            push_phone(out, "3", Stress::Unstressed);
            i += 2;
            continue;
        }

        // Skip doubled consonants (e.g. "tt" -> single "t").
        if i + 1 < n && bytes[i] == bytes[i + 1] && !is_en_vowel(bytes[i]) {
            i += 1;
            continue;
        }

        // Silent final 'e' when preceded by at least one vowel earlier in the word.
        if bytes[i] == b'e' && i + 1 == n && out[start_idx..].iter().any(|t| is_vowel_phone(t.phone))
        {
            i += 1;
            continue;
        }

        // Magic-e check: V + C + final 'e' triggers long vowel.
        let magic_e = i + 2 == n - 1 && !is_en_vowel(bytes[i + 1]) && bytes[i + 2] == b'e';

        match bytes[i] {
            b'a' => push_phone(out, if magic_e { "eI" } else { "{" }, Stress::Unstressed),
            b'e' => push_phone(out, if magic_e { "i" } else { "E" }, Stress::Unstressed),
            b'i' => push_phone(out, if magic_e { "aI" } else { "I" }, Stress::Unstressed),
            b'o' => push_phone(out, if magic_e { "oU" } else { "A" }, Stress::Unstressed),
            b'u' => push_phone(out, if magic_e { "u" } else { "V" }, Stress::Unstressed),
            b'y' => {
                if i == 0 {
                    push_phone(out, "j", Stress::Unstressed);
                } else {
                    push_phone(out, "i", Stress::Unstressed);
                }
            }
            b'b' => push_phone(out, "b", Stress::Unstressed),
            b'c' => {
                let soft = i + 1 < n && matches!(bytes[i + 1], b'e' | b'i' | b'y');
                push_phone(out, if soft { "s" } else { "k" }, Stress::Unstressed);
            }
            b'd' => push_phone(out, "d", Stress::Unstressed),
            b'f' => push_phone(out, "f", Stress::Unstressed),
            b'g' => {
                let soft = i + 1 < n && matches!(bytes[i + 1], b'e' | b'i' | b'y');
                push_phone(out, if soft { "dZ" } else { "g" }, Stress::Unstressed);
            }
            b'h' => push_phone(out, "h", Stress::Unstressed),
            b'j' => push_phone(out, "dZ", Stress::Unstressed),
            b'k' => push_phone(out, "k", Stress::Unstressed),
            b'l' => push_phone(out, "l", Stress::Unstressed),
            b'm' => push_phone(out, "m", Stress::Unstressed),
            b'n' => push_phone(out, "n", Stress::Unstressed),
            b'p' => push_phone(out, "p", Stress::Unstressed),
            b'q' => push_phone(out, "k", Stress::Unstressed),
            b'r' => push_phone(out, "r\\", Stress::Unstressed),
            b's' => push_phone(out, "s", Stress::Unstressed),
            b't' => push_phone(out, "t", Stress::Unstressed),
            b'v' => push_phone(out, "v", Stress::Unstressed),
            b'w' => push_phone(out, "w", Stress::Unstressed),
            b'x' => {
                push_phone(out, "k", Stress::Unstressed);
                push_phone(out, "s", Stress::Unstressed);
            }
            b'z' => push_phone(out, "z", Stress::Unstressed),
            _ => {}
        }
        i += 1;
    }

    // Assign primary stress to the first vowel nucleus of an OOV word.
    if let Some(first_v) = out[start_idx..].iter_mut().find(|t| is_vowel_phone(t.phone)) {
        first_v.stress = Stress::Primary;
    }
}

/// Compact front-coded BSD-2-Clause CMUdict binary lexicon (`MSCM` v1, 124k+ English words).
/// Generated offline via `tools/pack-cmudict/pack_cmudict.py`; zero startup allocations.
const EN_CMUDICT_BIN: &[u8] = include_bytes!("../data/en_cmudict.bin");

#[inline]
fn read_u32_le(data: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = data.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

/// Zero-allocation binary search + block scan over `EN_CMUDICT_BIN`.
fn lookup_en_cmudict(word: &str) -> Option<&'static [u8]> {
    let target = word.as_bytes();
    if target.is_empty() || target.len() > 64 || !word.is_ascii() {
        return None;
    }

    let data = EN_CMUDICT_BIN;
    if data.len() < 16 || &data[0..4] != b"MSCM" {
        return None;
    }
    let version = read_u32_le(data, 4)?;
    let num_blocks = read_u32_le(data, 8)? as usize;
    if version != 1 || num_blocks == 0 {
        return None;
    }

    let offsets_end = 16usize.checked_add(num_blocks.checked_mul(4)?)?;
    let blocks = data.get(offsets_end..)?;

    // Binary search over the first entry of each block (which always has prefix_len == 0).
    let mut lo = 0usize;
    let mut hi = num_blocks;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let blk_off = read_u32_le(data, 16 + mid * 4)? as usize;
        let suffix_len = *blocks.get(blk_off + 2)? as usize;
        let first_word = blocks.get(blk_off + 3..blk_off + 3 + suffix_len)?;
        if first_word <= target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    if lo == 0 {
        return None;
    }

    // Linear scan inside the single matching block (<= 32 front-coded words).
    let mut pos = read_u32_le(data, 16 + (lo - 1) * 4)? as usize;
    let count = *blocks.get(pos)? as usize;
    pos += 1;

    let mut cur = [0u8; 64];
    let mut cur_len = 0usize;

    for _ in 0..count {
        let prefix_len = *blocks.get(pos)? as usize;
        let suffix_len = *blocks.get(pos + 1)? as usize;
        pos += 2;

        let suffix = blocks.get(pos..pos + suffix_len)?;
        pos += suffix_len;

        let phone_len = *blocks.get(pos)? as usize;
        pos += 1;
        let phones = blocks.get(pos..pos + phone_len)?;
        pos += phone_len;

        if prefix_len > cur_len || prefix_len + suffix_len > cur.len() {
            return None;
        }
        cur[prefix_len..prefix_len + suffix_len].copy_from_slice(suffix);
        cur_len = prefix_len + suffix_len;

        match cur[..cur_len].cmp(target) {
            std::cmp::Ordering::Equal => return Some(phones),
            std::cmp::Ordering::Greater => return None,
            std::cmp::Ordering::Less => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmudict_binary_header_and_lookups_are_valid() {
        assert!(EN_CMUDICT_BIN.len() < 2_000_000);
        assert_eq!(&EN_CMUDICT_BIN[0..4], b"MSCM");
        assert_eq!(read_u32_le(EN_CMUDICT_BIN, 4), Some(1));
        let num_entries = read_u32_le(EN_CMUDICT_BIN, 12).expect("entry count");
        assert!(num_entries > 100_000, "expected full CMUdict, got {num_entries}");

        // Spot-check lookups across alphabet boundaries and irregular words.
        for word in ["a", "colonel", "hello", "mechanical", "psychology", "synthesis", "zebra"] {
            let packed = lookup_en_cmudict(word).expect("word must exist in CMUdict");
            assert!(!packed.is_empty());
            for &b in packed {
                assert!(PhoneId::from_raw(b & 0x3F).is_some());
                assert!((b >> 6) <= 2);
            }
        }
        assert!(lookup_en_cmudict("blorptastic").is_none());
    }
}
