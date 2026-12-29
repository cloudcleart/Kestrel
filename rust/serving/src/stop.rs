//! Suffix-aware stop-sequence matcher with incomplete UTF-8 holdback.

/// Outcome of feeding one incremental text segment into [`StopMatcher`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopMatchResult {
    /// Safe text delta ready to emit immediately to the client.
    pub delta: String,
    /// True if a configured stop string matched on this token.
    pub matched: bool,
}

/// Tracks accumulated output text, holds back only suffixes that can still
/// complete a stop string (or trailing `\u{FFFD}` from split multi-byte UTF-8),
/// and guarantees zero stop-string leakage across token boundaries.
#[derive(Debug, Clone)]
pub struct StopMatcher {
    stops: Vec<String>,
    max_stop_len: usize,
    full_text: String,
    emitted_bytes: usize,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            full_text: String::new(),
            emitted_bytes: 0,
        }
    }

    /// Feed a newly decoded text fragment from one generated token.
    pub fn push(&mut self, fragment: &str) -> StopMatchResult {
        self.full_text.push_str(fragment);
        if let Some(match_pos) = self.find_earliest_stop() {
            let safe_end = match_pos.max(self.emitted_bytes);
            let delta = self.full_text[self.emitted_bytes..safe_end].to_string();
            self.emitted_bytes = safe_end;
            return StopMatchResult {
                delta,
                matched: true,
            };
        }

        // Exclude trailing U+FFFD replacement chars produced by split UTF-8 tokens.
        let mut clean_end = self.full_text.len();
        while clean_end > self.emitted_bytes {
            let prefix = &self.full_text[..clean_end];
            if let Some(ch) = prefix.chars().next_back() {
                if ch == '\u{FFFD}' {
                    clean_end -= ch.len_utf8();
                    continue;
                }
            }
            break;
        }

        let holdback = suffix_holdback_bytes(&self.full_text[..clean_end], &self.stops);
        let safe_end = clean_end.saturating_sub(holdback).max(self.emitted_bytes);
        let delta = self.full_text[self.emitted_bytes..safe_end].to_string();
        self.emitted_bytes = safe_end;
        StopMatchResult {
            delta,
            matched: false,
        }
    }

    /// Flush any remaining unmatched buffered suffix on normal completion (EOS/length).
    pub fn finalize(&mut self, trailing: &str) -> StopMatchResult {
        self.full_text.push_str(trailing);
        if let Some(match_pos) = self.find_earliest_stop() {
            let safe_end = match_pos.max(self.emitted_bytes);
            let delta = self.full_text[self.emitted_bytes..safe_end].to_string();
            self.emitted_bytes = safe_end;
            return StopMatchResult {
                delta,
                matched: true,
            };
        }
        let delta = self.full_text[self.emitted_bytes..].to_string();
        self.emitted_bytes = self.full_text.len();
        StopMatchResult {
            delta,
            matched: false,
        }
    }

    fn find_earliest_stop(&self) -> Option<usize> {
        if self.stops.is_empty() {
            return None;
        }
        let mut start = self.emitted_bytes.saturating_sub(self.max_stop_len);
        while start > 0 && !self.full_text.is_char_boundary(start) {
            start -= 1;
        }
        let slice = &self.full_text[start..];
        let mut earliest: Option<usize> = None;
        for stop in &self.stops {
            if let Some(rel) = slice.find(stop.as_str()) {
                let abs = start + rel;
                earliest = Some(match earliest {
                    Some(prev) => prev.min(abs),
                    None => abs,
                });
            }
        }
        earliest
    }
}

/// Return the byte length of the longest trailing suffix of `text` that is a
/// proper prefix of any stop string.
fn suffix_holdback_bytes(text: &str, stops: &[String]) -> usize {
    let mut holdback = 0usize;
    for stop in stops {
        // Walk char boundaries of `stop` strictly shorter than `stop.len()`.
        for (idx, _) in stop.char_indices().skip(1) {
            if idx > text.len() || idx <= holdback {
                continue;
            }
            if text.ends_with(&stop[..idx]) {
                holdback = idx;
            }
        }
    }
    holdback
}
