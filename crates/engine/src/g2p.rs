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
        Boundary::Question => 4,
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
                '.' | '!' => set_boundary(&mut out, Boundary::Statement),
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
                '.' | '!' => set_boundary(&mut out, Boundary::Statement),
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
                '.' | '!' => set_boundary(&mut out, Boundary::Statement),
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
    // 1. Direct lookup in compact CMUdict-derived core lexicon.
    if let Some(pron) = lookup_en_lexicon(word) {
        emit_en_pron(pron, out);
        return;
    }

    // 2. Simple inflectional suffix stripping against lexicon (-s, -es, -ed, -ing, -ly).
    if let Some(stem) = word.strip_suffix("ing") {
        if let Some(pron) = lookup_en_lexicon(stem) {
            emit_en_pron(pron, out);
            push_phone(out, "I", Stress::Unstressed);
            push_phone(out, "N", Stress::Unstressed);
            return;
        }
        let stem_e = format!("{stem}e");
        if let Some(pron) = lookup_en_lexicon(&stem_e) {
            emit_en_pron(pron, out);
            push_phone(out, "I", Stress::Unstressed);
            push_phone(out, "N", Stress::Unstressed);
            return;
        }
    }
    if let Some(stem) = word.strip_suffix("ly") {
        if let Some(pron) = lookup_en_lexicon(stem) {
            emit_en_pron(pron, out);
            push_phone(out, "l", Stress::Unstressed);
            push_phone(out, "i", Stress::Unstressed);
            return;
        }
    }
    if let Some(stem) = word.strip_suffix("ed") {
        if let Some(pron) = lookup_en_lexicon(stem) {
            emit_en_pron(pron, out);
            push_phone(out, "d", Stress::Unstressed);
            return;
        }
        let stem_e = format!("{stem}e");
        if let Some(pron) = lookup_en_lexicon(&stem_e) {
            emit_en_pron(pron, out);
            push_phone(out, "d", Stress::Unstressed);
            return;
        }
    }
    if let Some(stem) = word.strip_suffix('s') {
        if let Some(pron) = lookup_en_lexicon(stem) {
            emit_en_pron(pron, out);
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

    // 3. Deterministic letter-to-sound (LTS) fallback for OOV words.
    english_lts_fallback(word, out);
}

fn emit_en_pron(pron: &str, out: &mut Vec<G2pToken>) {
    for tok in pron.split_whitespace() {
        let (stress, sym) = if let Some(rest) = tok.strip_prefix('\'') {
            (Stress::Primary, rest)
        } else if let Some(rest) = tok.strip_prefix(',') {
            (Stress::Secondary, rest)
        } else {
            (Stress::Unstressed, tok)
        };
        push_phone(out, sym, stress);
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

/// Compact embedded CMUdict-derived core English lexicon (sorted for binary search,
/// zero heap allocation, easily expandable via offline packing).
fn lookup_en_lexicon(word: &str) -> Option<&'static str> {
    EN_LEXICON
        .binary_search_by_key(&word, |&(w, _)| w)
        .ok()
        .map(|idx| EN_LEXICON[idx].1)
}

const EN_LEXICON: &[(&str, &str)] = &[
    ("a", "@"),
    ("about", "@ b 'aU t"),
    ("above", "@ b 'V v"),
    ("active", "'{ k t I v"),
    ("after", "'{ f t 3"),
    ("again", "@ g 'E n"),
    ("all", "'O l"),
    ("also", "'O l s oU"),
    ("always", "'O l w eI z"),
    ("am", "{ m"),
    ("an", "{ n"),
    ("and", "{ n d"),
    ("any", "'E n i"),
    ("api", "'eI p 'i 'aI"),
    ("are", "A r\\"),
    ("around", "@ r\\ 'aU n d"),
    ("as", "{ z"),
    ("at", "{ t"),
    ("audio", "'O d i oU"),
    ("back", "b '{ k"),
    ("be", "b 'i"),
    ("because", "b I k 'O z"),
    ("been", "b 'I n"),
    ("before", "b I f 'O r\\"),
    ("being", "b 'i I N"),
    ("best", "b 'E s t"),
    ("better", "b 'E 4 3"),
    ("between", "b I t w 'i n"),
    ("big", "b 'I g"),
    ("both", "b 'oU T"),
    ("but", "b V t"),
    ("by", "b 'aI"),
    ("call", "k 'O l"),
    ("can", "k '{ n"),
    ("cannot", "k '{ n A t"),
    ("change", "tS 'eI n dZ"),
    ("check", "tS 'E k"),
    ("clear", "k l 'I r\\"),
    ("code", "k 'oU d"),
    ("come", "k 'V m"),
    ("complete", "k @ m p l 'i t"),
    ("computer", "k @ m p j 'u 4 3"),
    ("control", "k @ n t r\\ 'oU l"),
    ("core", "k 'O r\\"),
    ("could", "k 'U d"),
    ("cpu", "s 'i p 'i j 'u"),
    ("data", "d 'eI 4 @"),
    ("day", "d 'eI"),
    ("did", "d 'I d"),
    ("different", "d 'I f r\\ @ n t"),
    ("do", "d 'u"),
    ("doctor", "d 'A k t 3"),
    ("does", "d 'V z"),
    ("done", "d 'V n"),
    ("down", "d 'aU n"),
    ("dr", "d 'A k t 3"),
    ("each", "'i tS"),
    ("eight", "'eI t"),
    ("eighteen", "eI t 'i n"),
    ("eighty", "'eI 4 i"),
    ("eleven", "I l 'E v @ n"),
    ("engine", "'E n dZ I n"),
    ("english", "'I N g l I S"),
    ("enough", "I n 'V f"),
    ("error", "'E r\\ 3"),
    ("even", "'i v @ n"),
    ("every", "'E v r\\ i"),
    ("fast", "f '{ s t"),
    ("feel", "f 'i l"),
    ("fifteen", "f I f t 'i n"),
    ("fifty", "f 'I f t i"),
    ("filter", "f 'I l t 3"),
    ("find", "f 'aI n d"),
    ("fine", "f 'aI n"),
    ("first", "f '3 s t"),
    ("five", "f 'aI v"),
    ("for", "f O r\\"),
    ("forty", "f 'O r\\ 4 i"),
    ("four", "f 'O r\\"),
    ("fourteen", "f O r\\ t 'i n"),
    ("frame", "f r\\ 'eI m"),
    ("from", "f r\\ V m"),
    ("full", "f 'U l"),
    ("get", "g 'E t"),
    ("give", "g 'I v"),
    ("go", "g 'oU"),
    ("good", "g 'U d"),
    ("great", "g r\\ 'eI t"),
    ("had", "h '{ d"),
    ("happy", "h '{ p i"),
    ("has", "h '{ z"),
    ("have", "h '{ v"),
    ("he", "h 'i"),
    ("hear", "h 'I r\\"),
    ("hello", "h @ l 'oU"),
    ("help", "h 'E l p"),
    ("her", "h '3"),
    ("here", "h 'I r\\"),
    ("hey", "h 'eI"),
    ("hi", "h 'aI"),
    ("high", "h 'aI"),
    ("him", "h 'I m"),
    ("his", "h 'I z"),
    ("how", "h 'aU"),
    ("human", "h j 'u m @ n"),
    ("hundred", "h 'V n d r\\ @ d"),
    ("i", "'aI"),
    ("i'm", "'aI m"),
    ("if", "I f"),
    ("in", "I n"),
    ("input", "'I n p U t"),
    ("into", "'I n t u"),
    ("is", "I z"),
    ("it", "I t"),
    ("it's", "I t s"),
    ("its", "I t s"),
    ("japanese", "dZ ,{ p @ n 'i z"),
    ("just", "dZ 'V s t"),
    ("keep", "k 'i p"),
    ("know", "n 'oU"),
    ("language", "l '{ N g w I dZ"),
    ("last", "l '{ s t"),
    ("let", "l 'E t"),
    ("light", "l 'aI t"),
    ("like", "l 'aI k"),
    ("line", "l 'aI n"),
    ("listen", "l 'I s @ n"),
    ("little", "l 'I 4 @ l"),
    ("live", "l 'I v"),
    ("load", "l 'oU d"),
    ("local", "l 'oU k @ l"),
    ("long", "l 'O N"),
    ("look", "l 'U k"),
    ("low", "l 'oU"),
    ("machine", "m @ S 'i n"),
    ("make", "m 'eI k"),
    ("many", "m 'E n i"),
    ("may", "m 'eI"),
    ("me", "m 'i"),
    ("mechanical", "m @ k '{ n I k @ l"),
    ("metallic", "m @ t '{ l I k"),
    ("might", "m 'aI t"),
    ("model", "m 'A d @ l"),
    ("more", "m 'O r\\"),
    ("morning", "m 'O r\\ n I N"),
    ("most", "m 'oU s t"),
    ("mr", "m 'I s t 3"),
    ("ms", "m 'I z"),
    ("much", "m 'V tS"),
    ("music", "m j 'u z I k"),
    ("must", "m 'V s t"),
    ("my", "m 'aI"),
    ("name", "n 'eI m"),
    ("need", "n 'i d"),
    ("neutral", "n 'u t r\\ @ l"),
    ("never", "n 'E v 3"),
    ("new", "n 'u"),
    ("next", "n 'E k s t"),
    ("nice", "n 'aI s"),
    ("night", "n 'aI t"),
    ("nine", "n 'aI n"),
    ("nineteen", "n aI n t 'i n"),
    ("ninety", "n 'aI n 4 i"),
    ("no", "n 'oU"),
    ("noise", "n 'OI z"),
    ("not", "n 'A t"),
    ("now", "n 'aU"),
    ("number", "n 'V m b 3"),
    ("of", "@ v"),
    ("off", "'O f"),
    ("offline", "'O f l ,aI n"),
    ("ok", "oU k 'eI"),
    ("okay", "oU k 'eI"),
    ("old", "'oU l d"),
    ("on", "'A n"),
    ("one", "w 'V n"),
    ("online", "'A n l ,aI n"),
    ("only", "'oU n l i"),
    ("open", "'oU p @ n"),
    ("or", "O r\\"),
    ("other", "'V D 3"),
    ("our", "'aU 3"),
    ("out", "'aU t"),
    ("output", "'aU t p U t"),
    ("over", "'oU v 3"),
    ("people", "p 'i p @ l"),
    ("phase", "f 'eI z"),
    ("phone", "f 'oU n"),
    ("pitch", "p 'I tS"),
    ("play", "p l 'eI"),
    ("please", "p l 'i z"),
    ("power", "p 'aU 3"),
    ("preset", "p r\\ 'i s ,E t"),
    ("project", "p r\\ 'A dZ E k t"),
    ("pure", "p j 'U r\\"),
    ("quiet", "k w 'aI @ t"),
    ("ready", "r\\ 'E d i"),
    ("real", "r\\ 'i l"),
    ("really", "r\\ 'i l i"),
    ("right", "r\\ 'aI t"),
    ("robot", "r\\ 'oU b A t"),
    ("robotic", "r\\ oU b 'A 4 I k"),
    ("run", "r\\ 'V n"),
    ("rust", "r\\ 'V s t"),
    ("said", "s 'E d"),
    ("same", "s 'eI m"),
    ("sample", "s '{ m p @ l"),
    ("say", "s 'eI"),
    ("second", "s 'E k @ n d"),
    ("see", "s 'i"),
    ("seven", "s 'E v @ n"),
    ("seventeen", "s E v @ n t 'i n"),
    ("seventy", "s 'E v @ n 4 i"),
    ("she", "S 'i"),
    ("should", "S 'U d"),
    ("signal", "s 'I g n @ l"),
    ("simple", "s 'I m p @ l"),
    ("six", "s 'I k s"),
    ("sixteen", "s I k s t 'i n"),
    ("sixty", "s 'I k s t i"),
    ("slow", "s l 'oU"),
    ("small", "s m 'O l"),
    ("smooth", "s m 'u D"),
    ("so", "s 'oU"),
    ("soft", "s 'O f t"),
    ("some", "s 'V m"),
    ("something", "s 'V m T I N"),
    ("sound", "s 'aU n d"),
    ("spanish", "s p '{ n I S"),
    ("speak", "s p 'i k"),
    ("speech", "s p 'i tS"),
    ("speed", "s p 'i d"),
    ("start", "s t 'A r\\ t"),
    ("static", "s t '{ 4 I k"),
    ("status", "s t '{ 4 @ s"),
    ("still", "s t 'I l"),
    ("stop", "s t 'A p"),
    ("stream", "s t r\\ 'i m"),
    ("sure", "S 'U r\\"),
    ("synthesis", "s 'I n T @ s I s"),
    ("synthesize", "s 'I n T @ s ,aI z"),
    ("system", "s 'I s t @ m"),
    ("take", "t 'eI k"),
    ("talk", "t 'O k"),
    ("tell", "t 'E l"),
    ("ten", "t 'E n"),
    ("test", "t 'E s t"),
    ("text", "t 'E k s t"),
    ("than", "D '{ n"),
    ("thank", "T '{ N k"),
    ("thanks", "T '{ N k s"),
    ("that", "D '{ t"),
    ("the", "D @"),
    ("their", "D 'E r\\"),
    ("them", "D 'E m"),
    ("then", "D 'E n"),
    ("there", "D 'E r\\"),
    ("these", "D 'i z"),
    ("they", "D 'eI"),
    ("thing", "T 'I N"),
    ("think", "T 'I N k"),
    ("thirteen", "T 3 t 'i n"),
    ("thirty", "T '3 4 i"),
    ("this", "D 'I s"),
    ("those", "D 'oU z"),
    ("though", "D 'oU"),
    ("thought", "T 'O t"),
    ("thousand", "T 'aU z @ n d"),
    ("three", "T r\\ 'i"),
    ("through", "T r\\ 'u"),
    ("time", "t 'aI m"),
    ("to", "t u"),
    ("today", "t @ d 'eI"),
    ("too", "t 'u"),
    ("tts", "t 'i t 'i 'E s"),
    ("tune", "t 'u n"),
    ("twelve", "t w 'E l v"),
    ("twenty", "t w 'E n 4 i"),
    ("two", "t 'u"),
    ("up", "'V p"),
    ("us", "'V s"),
    ("use", "j 'u z"),
    ("very", "v 'E r\\ i"),
    ("voice", "v 'OI s"),
    ("volume", "v 'A l j u m"),
    ("vowel", "v 'aU @ l"),
    ("want", "w 'A n t"),
    ("was", "w 'V z"),
    ("water", "w 'O 4 3"),
    ("wave", "w 'eI v"),
    ("way", "w 'eI"),
    ("we", "w 'i"),
    ("welcome", "w 'E l k @ m"),
    ("well", "w 'E l"),
    ("were", "w '3"),
    ("what", "w 'V t"),
    ("when", "w 'E n"),
    ("where", "w 'E r\\"),
    ("which", "w 'I tS"),
    ("while", "w 'aI l"),
    ("who", "h 'u"),
    ("why", "w 'aI"),
    ("will", "w 'I l"),
    ("with", "w 'I D"),
    ("without", "w I D 'aU t"),
    ("word", "w '3 d"),
    ("work", "w '3 k"),
    ("world", "w '3 l d"),
    ("would", "w 'U d"),
    ("write", "r\\ 'aI t"),
    ("yes", "j 'E s"),
    ("you", "j 'u"),
    ("you're", "j 'U r\\"),
    ("your", "j 'O r\\"),
    ("zero", "z 'I r\\ oU"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn en_lexicon_is_strictly_sorted_and_uses_valid_phones() {
        for pair in EN_LEXICON.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "EN_LEXICON out of order: '{}' >= '{}'",
                pair[0].0,
                pair[1].0
            );
        }
        for &(word, pron) in EN_LEXICON {
            for tok in pron.split_whitespace() {
                let sym = tok.trim_start_matches(['\'', ',']);
                assert!(
                    PhoneId::from_symbol(sym).is_some(),
                    "EN_LEXICON word '{word}' has invalid phone '{sym}'"
                );
            }
        }
    }
}
