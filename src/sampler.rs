//! Fast zero-dependency token sampler: greedy, temperature, top-k, min-p, top-p, repeat penalty.

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self::default()
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && (self.repeat_penalty - 1.0).abs() < 1e-6
    }
}

pub struct Sampler {
    pub params: SamplingParams,
    rng: u64,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = if params.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { params.seed };
        Self { params, rng: seed }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (v as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        if self.params.is_greedy() {
            return argmax(logits);
        }
        // Apply repeat penalty into a local candidate vector (or copy only penalized indices)
        let mut scores = logits.to_vec();
        if (self.params.repeat_penalty - 1.0).abs() > 1e-6 && !history.is_empty() {
            let start = history.len().saturating_sub(self.params.repeat_last_n);
            let rp = self.params.repeat_penalty;
            for &id in &history[start..] {
                if let Some(s) = scores.get_mut(id as usize) {
                    if *s > 0.0 {
                        *s /= rp;
                    } else {
                        *s *= rp;
                    }
                }
            }
        }
        if self.params.temperature <= 0.0 {
            return argmax(&scores);
        }

        let inv_t = 1.0 / self.params.temperature.max(1e-5);
        // Find top-k (or full vocab if top_k == 0)
        let mut max_v = f32::NEG_INFINITY;
        for &v in &scores {
            if v > max_v {
                max_v = v;
            }
        }
        // Pre-filter with min_p in logit space (`v >= max_v + temp * ln(min_p)`) when min_p > 0
        let min_thresh = if self.params.min_p > 0.0 && self.params.min_p < 1.0 {
            max_v + self.params.temperature * self.params.min_p.ln()
        } else {
            f32::NEG_INFINITY
        };

        let mut cands: Vec<(u32, f32)> = scores
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v >= min_thresh { Some((i as u32, v)) } else { None })
            .collect();
        if cands.is_empty() {
            return argmax(&scores);
        }
        let k = if self.params.top_k > 0 { self.params.top_k.min(cands.len()) } else { cands.len() };
        if k < cands.len() {
            cands.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            cands.truncate(k);
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        // Softmax over candidates
        let cmax = cands[0].1;
        let mut sum = 0.0f32;
        for (_, v) in &mut cands {
            *v = ((*v - cmax) * inv_t).exp();
            sum += *v;
        }
        let inv_sum = 1.0 / sum.max(1e-12);
        for (_, v) in &mut cands {
            *v *= inv_sum;
        }

        // Top-p (nucleus) cutoff
        let mut cum = 0.0f32;
        let mut keep = cands.len();
        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            for (idx, &(_, p)) in cands.iter().enumerate() {
                cum += p;
                if cum >= self.params.top_p {
                    keep = idx + 1;
                    break;
                }
            }
        }
        cands.truncate(keep.max(1));
        let total: f32 = cands.iter().map(|(_, p)| *p).sum();
        let mut u = self.next_f32() * total;
        for &(id, p) in &cands {
            u -= p;
            if u <= 0.0 {
                return id;
            }
        }
        cands[0].0
    }

    /// Sample a token while restricting candidates to those accepted by `is_valid(id)`.
    /// Uses an O(1) fast path whenever unconstrained top-1 (or top-p/min-p candidates)
    /// are already valid, falling back to a full-vocab constrained scan only when needed.
    pub fn sample_with_filter<F>(&mut self, logits: &[f32], history: &[u32], mut is_valid: F) -> u32
    where
        F: FnMut(u32) -> bool,
    {
        if self.params.is_greedy() {
            let top = argmax(logits);
            if is_valid(top) {
                return top;
            }
            let mut best_i = None;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v && is_valid(i as u32) {
                    best_v = v;
                    best_i = Some(i as u32);
                }
            }
            return best_i.unwrap_or(top);
        }

        let mut scores = logits.to_vec();
        if (self.params.repeat_penalty - 1.0).abs() > 1e-6 && !history.is_empty() {
            let start = history.len().saturating_sub(self.params.repeat_last_n);
            let rp = self.params.repeat_penalty;
            for &id in &history[start..] {
                if let Some(s) = scores.get_mut(id as usize) {
                    if *s > 0.0 {
                        *s /= rp;
                    } else {
                        *s *= rp;
                    }
                }
            }
        }
        if self.params.temperature <= 0.0 {
            let top = argmax(&scores);
            if is_valid(top) {
                return top;
            }
            let mut best_i = top;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in scores.iter().enumerate() {
                if v > best_v && is_valid(i as u32) {
                    best_v = v;
                    best_i = i as u32;
                }
            }
            return best_i;
        }

        let inv_t = 1.0 / self.params.temperature.max(1e-5);
        let mut max_v = f32::NEG_INFINITY;
        for &v in &scores {
            if v > max_v {
                max_v = v;
            }
        }
        let min_thresh = if self.params.min_p > 0.0 && self.params.min_p < 1.0 {
            max_v + self.params.temperature * self.params.min_p.ln()
        } else {
            f32::NEG_INFINITY
        };
        let mut cands: Vec<(u32, f32)> = scores
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                if v >= min_thresh && is_valid(i as u32) {
                    Some((i as u32, v))
                } else {
                    None
                }
            })
            .collect();

        // Fallback: if all high-probability tokens violated the constraint, recompute over all valid tokens.
        if cands.is_empty() {
            let mut vmax = f32::NEG_INFINITY;
            let mut valid_all: Vec<(u32, f32)> = Vec::new();
            for (i, &v) in scores.iter().enumerate() {
                if is_valid(i as u32) {
                    if v > vmax {
                        vmax = v;
                    }
                    valid_all.push((i as u32, v));
                }
            }
            if valid_all.is_empty() {
                return argmax(&scores);
            }
            let vthresh = if self.params.min_p > 0.0 && self.params.min_p < 1.0 {
                vmax + self.params.temperature * self.params.min_p.ln()
            } else {
                f32::NEG_INFINITY
            };
            cands = valid_all.into_iter().filter(|&(_, v)| v >= vthresh).collect();
            if cands.is_empty() {
                return argmax(&scores);
            }
        }

        let k = if self.params.top_k > 0 { self.params.top_k.min(cands.len()) } else { cands.len() };
        if k < cands.len() {
            cands.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            cands.truncate(k);
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let cmax = cands[0].1;
        let mut sum = 0.0f32;
        for (_, v) in &mut cands {
            *v = ((*v - cmax) * inv_t).exp();
            sum += *v;
        }
        let inv_sum = 1.0 / sum.max(1e-12);
        for (_, v) in &mut cands {
            *v *= inv_sum;
        }
        let mut cum = 0.0f32;
        let mut keep = cands.len();
        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            for (idx, &(_, p)) in cands.iter().enumerate() {
                cum += p;
                if cum >= self.params.top_p {
                    keep = idx + 1;
                    break;
                }
            }
        }
        cands.truncate(keep.max(1));
        let total: f32 = cands.iter().map(|(_, p)| *p).sum();
        let mut u = self.next_f32() * total;
        for &(id, p) in &cands {
            u -= p;
            if u <= 0.0 {
                return id;
            }
        }
        cands[0].0
    }
}

/// Incremental RFC-8259 JSON-object (`{ ... }`) byte-level FSM for constrained decoding
/// (`response_format: { "type": "json_object" }` / `--json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonContainer {
    Obj,
    Arr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EscState {
    None,
    Slash,
    Hex(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonMode {
    BeforeRoot,
    ObjStart,
    ObjNeedKey,
    ObjAfterKey,
    ArrStart,
    ExpectVal,
    InStr { for_key: bool, esc: EscState },
    NumSign,
    NumZero,
    NumInt,
    NumDot,
    NumFrac,
    NumExpSign,
    NumExpNeedDigit,
    NumExp,
    LitTrue(u8),
    LitFalse(u8),
    LitNull(u8),
    AfterVal,
    Done,
}

#[derive(Debug, Clone)]
pub struct JsonConstraint {
    mode: JsonMode,
    stack: Vec<JsonContainer>,
    ws_run: u8,
    max_depth: usize,
}

impl Default for JsonConstraint {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonConstraint {
    pub fn new() -> Self {
        Self {
            mode: JsonMode::BeforeRoot,
            stack: Vec::with_capacity(16),
            ws_run: 0,
            max_depth: 32,
        }
    }

    pub fn is_done(&self) -> bool {
        self.mode == JsonMode::Done && self.stack.is_empty()
    }

    #[inline]
    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\n' | b'\r')
    }

    #[inline]
    fn after_value(&mut self) {
        if self.stack.is_empty() {
            self.mode = JsonMode::Done;
        } else {
            self.mode = JsonMode::AfterVal;
        }
    }

    /// Feed a single byte; returns `false` if the byte violates JSON-object grammar.
    pub fn feed_byte(&mut self, b: u8) -> bool {
        match self.mode {
            JsonMode::InStr { for_key, esc } => {
                self.ws_run = 0;
                match esc {
                    EscState::None => match b {
                        b'\\' => {
                            self.mode = JsonMode::InStr { for_key, esc: EscState::Slash };
                            true
                        }
                        b'"' => {
                            if for_key {
                                self.mode = JsonMode::ObjAfterKey;
                            } else {
                                self.after_value();
                            }
                            true
                        }
                        0x00..=0x1F => false,
                        _ => true,
                    },
                    EscState::Slash => match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.mode = JsonMode::InStr { for_key, esc: EscState::None };
                            true
                        }
                        b'u' => {
                            self.mode = JsonMode::InStr { for_key, esc: EscState::Hex(4) };
                            true
                        }
                        _ => false,
                    },
                    EscState::Hex(rem) => {
                        if b.is_ascii_hexdigit() {
                            let next = if rem <= 1 { EscState::None } else { EscState::Hex(rem - 1) };
                            self.mode = JsonMode::InStr { for_key, esc: next };
                            true
                        } else {
                            false
                        }
                    }
                }
            }
            JsonMode::BeforeRoot => {
                if Self::is_ws(b) {
                    if self.ws_run >= 8 {
                        return false;
                    }
                    self.ws_run += 1;
                    true
                } else if b == b'{' {
                    self.ws_run = 0;
                    self.stack.push(JsonContainer::Obj);
                    self.mode = JsonMode::ObjStart;
                    true
                } else {
                    false
                }
            }
            JsonMode::ObjStart => {
                if Self::is_ws(b) {
                    if self.ws_run >= 16 {
                        return false;
                    }
                    self.ws_run += 1;
                    true
                } else if b == b'}' {
                    self.ws_run = 0;
                    self.stack.pop();
                    self.after_value();
                    true
                } else if b == b'"' {
                    self.ws_run = 0;
                    self.mode = JsonMode::InStr { for_key: true, esc: EscState::None };
                    true
                } else {
                    false
                }
            }
            JsonMode::ObjNeedKey => {
                if Self::is_ws(b) {
                    if self.ws_run >= 16 {
                        return false;
                    }
                    self.ws_run += 1;
                    true
                } else if b == b'"' {
                    self.ws_run = 0;
                    self.mode = JsonMode::InStr { for_key: true, esc: EscState::None };
                    true
                } else {
                    false
                }
            }
            JsonMode::ObjAfterKey => {
                if Self::is_ws(b) {
                    if self.ws_run >= 16 {
                        return false;
                    }
                    self.ws_run += 1;
                    true
                } else if b == b':' {
                    self.ws_run = 0;
                    self.mode = JsonMode::ExpectVal;
                    true
                } else {
                    false
                }
            }
            JsonMode::ArrStart => {
                if Self::is_ws(b) {
                    if self.ws_run >= 16 {
                        return false;
                    }
                    self.ws_run += 1;
                    true
                } else if b == b']' {
                    self.ws_run = 0;
                    self.stack.pop();
                    self.after_value();
                    true
                } else {
                    self.mode = JsonMode::ExpectVal;
                    self.feed_byte(b)
                }
            }
            JsonMode::ExpectVal => {
                if Self::is_ws(b) {
                    if self.ws_run >= 16 {
                        return false;
                    }
                    self.ws_run += 1;
                    true
                } else {
                    self.ws_run = 0;
                    match b {
                        b'{' => {
                            if self.stack.len() >= self.max_depth {
                                return false;
                            }
                            self.stack.push(JsonContainer::Obj);
                            self.mode = JsonMode::ObjStart;
                            true
                        }
                        b'[' => {
                            if self.stack.len() >= self.max_depth {
                                return false;
                            }
                            self.stack.push(JsonContainer::Arr);
                            self.mode = JsonMode::ArrStart;
                            true
                        }
                        b'"' => {
                            self.mode = JsonMode::InStr { for_key: false, esc: EscState::None };
                            true
                        }
                        b'-' => {
                            self.mode = JsonMode::NumSign;
                            true
                        }
                        b'0' => {
                            self.mode = JsonMode::NumZero;
                            true
                        }
                        b'1'..=b'9' => {
                            self.mode = JsonMode::NumInt;
                            true
                        }
                        b't' => {
                            self.mode = JsonMode::LitTrue(0);
                            true
                        }
                        b'f' => {
                            self.mode = JsonMode::LitFalse(0);
                            true
                        }
                        b'n' => {
                            self.mode = JsonMode::LitNull(0);
                            true
                        }
                        _ => false,
                    }
                }
            }
            JsonMode::NumSign => {
                self.ws_run = 0;
                match b {
                    b'0' => {
                        self.mode = JsonMode::NumZero;
                        true
                    }
                    b'1'..=b'9' => {
                        self.mode = JsonMode::NumInt;
                        true
                    }
                    _ => false,
                }
            }
            JsonMode::NumZero => match b {
                b'.' => {
                    self.mode = JsonMode::NumDot;
                    true
                }
                b'e' | b'E' => {
                    self.mode = JsonMode::NumExpSign;
                    true
                }
                _ => {
                    self.after_value();
                    self.feed_byte(b)
                }
            },
            JsonMode::NumInt => match b {
                b'0'..=b'9' => true,
                b'.' => {
                    self.mode = JsonMode::NumDot;
                    true
                }
                b'e' | b'E' => {
                    self.mode = JsonMode::NumExpSign;
                    true
                }
                _ => {
                    self.after_value();
                    self.feed_byte(b)
                }
            },
            JsonMode::NumDot => match b {
                b'0'..=b'9' => {
                    self.mode = JsonMode::NumFrac;
                    true
                }
                _ => false,
            },
            JsonMode::NumFrac => match b {
                b'0'..=b'9' => true,
                b'e' | b'E' => {
                    self.mode = JsonMode::NumExpSign;
                    true
                }
                _ => {
                    self.after_value();
                    self.feed_byte(b)
                }
            },
            JsonMode::NumExpSign => match b {
                b'+' | b'-' => {
                    self.mode = JsonMode::NumExpNeedDigit;
                    true
                }
                b'0'..=b'9' => {
                    self.mode = JsonMode::NumExp;
                    true
                }
                _ => false,
            },
            JsonMode::NumExpNeedDigit => match b {
                b'0'..=b'9' => {
                    self.mode = JsonMode::NumExp;
                    true
                }
                _ => false,
            },
            JsonMode::NumExp => match b {
                b'0'..=b'9' => true,
                _ => {
                    self.after_value();
                    self.feed_byte(b)
                }
            },
            JsonMode::LitTrue(i) => {
                const REM: &[u8] = b"rue";
                if b == REM[i as usize] {
                    if i + 1 == REM.len() as u8 {
                        self.after_value();
                    } else {
                        self.mode = JsonMode::LitTrue(i + 1);
                    }
                    true
                } else {
                    false
                }
            }
            JsonMode::LitFalse(i) => {
                const REM: &[u8] = b"alse";
                if b == REM[i as usize] {
                    if i + 1 == REM.len() as u8 {
                        self.after_value();
                    } else {
                        self.mode = JsonMode::LitFalse(i + 1);
                    }
                    true
                } else {
                    false
                }
            }
            JsonMode::LitNull(i) => {
                const REM: &[u8] = b"ull";
                if b == REM[i as usize] {
                    if i + 1 == REM.len() as u8 {
                        self.after_value();
                    } else {
                        self.mode = JsonMode::LitNull(i + 1);
                    }
                    true
                } else {
                    false
                }
            }
            JsonMode::AfterVal => {
                if Self::is_ws(b) {
                    if self.ws_run >= 16 {
                        return false;
                    }
                    self.ws_run += 1;
                    true
                } else if b == b',' {
                    self.ws_run = 0;
                    match self.stack.last() {
                        Some(JsonContainer::Obj) => {
                            self.mode = JsonMode::ObjNeedKey;
                            true
                        }
                        Some(JsonContainer::Arr) => {
                            self.mode = JsonMode::ExpectVal;
                            true
                        }
                        None => false,
                    }
                } else if b == b'}' {
                    self.ws_run = 0;
                    if self.stack.last() == Some(&JsonContainer::Obj) {
                        self.stack.pop();
                        self.after_value();
                        true
                    } else {
                        false
                    }
                } else if b == b']' {
                    self.ws_run = 0;
                    if self.stack.last() == Some(&JsonContainer::Arr) {
                        self.stack.pop();
                        self.after_value();
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            JsonMode::Done => {
                if Self::is_ws(b) && self.ws_run < 4 {
                    self.ws_run += 1;
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Fast O(1) first-byte pre-filter without cloning the stack.
    #[inline]
    pub fn may_accept_first_byte(&self, b: u8) -> bool {
        match self.mode {
            JsonMode::InStr { esc: EscState::None, .. } => b >= 0x20,
            JsonMode::InStr { esc: EscState::Slash, .. } => {
                matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u')
            }
            JsonMode::InStr { esc: EscState::Hex(_), .. } => b.is_ascii_hexdigit(),
            JsonMode::BeforeRoot => b == b'{' || (Self::is_ws(b) && self.ws_run < 8),
            JsonMode::ObjStart => b == b'"' || b == b'}' || (Self::is_ws(b) && self.ws_run < 16),
            JsonMode::ObjNeedKey => b == b'"' || (Self::is_ws(b) && self.ws_run < 16),
            JsonMode::ObjAfterKey => b == b':' || (Self::is_ws(b) && self.ws_run < 16),
            JsonMode::ArrStart => {
                b == b']'
                    || matches!(b, b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n')
                    || (Self::is_ws(b) && self.ws_run < 16)
            }
            JsonMode::ExpectVal => {
                matches!(b, b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n')
                    || (Self::is_ws(b) && self.ws_run < 16)
            }
            JsonMode::NumSign => matches!(b, b'0'..=b'9'),
            JsonMode::NumDot | JsonMode::NumExpNeedDigit => matches!(b, b'0'..=b'9'),
            JsonMode::NumExpSign => matches!(b, b'+' | b'-' | b'0'..=b'9'),
            JsonMode::LitTrue(i) => b == b"rue"[i as usize],
            JsonMode::LitFalse(i) => b == b"alse"[i as usize],
            JsonMode::LitNull(i) => b == b"ull"[i as usize],
            JsonMode::AfterVal => {
                b == b',' || b == b'}' || b == b']' || (Self::is_ws(b) && self.ws_run < 16)
            }
            JsonMode::Done => Self::is_ws(b) && self.ws_run < 4,
            JsonMode::NumZero | JsonMode::NumInt | JsonMode::NumFrac | JsonMode::NumExp => {
                matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b',' | b'}' | b']') || Self::is_ws(b)
            }
        }
    }

    /// Check if feeding all bytes of a token piece keeps the JSON object valid.
    pub fn can_accept(&self, bytes: &[u8]) -> bool {
        let Some(&b0) = bytes.first() else {
            return false;
        };
        if !self.may_accept_first_byte(b0) {
            return false;
        }
        let mut copy = self.clone();
        for &b in bytes {
            if !copy.feed_byte(b) {
                return false;
            }
        }
        true
    }

    /// Advance the FSM by a committed token's bytes.
    pub fn advance(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.feed_byte(b) {
                return false;
            }
        }
        true
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i as u32;
        }
    }
    best_i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_temperature_sampling() {
        let logits = vec![-1.0, 2.5, 5.0, 4.8, 0.0];
        let mut sg = Sampler::new(SamplingParams::greedy());
        assert_eq!(sg.sample(&logits, &[]), 2);
        let mut st = Sampler::new(SamplingParams {
            temperature: 0.7,
            top_k: 2,
            top_p: 0.9,
            min_p: 0.05,
            ..Default::default()
        });
        for _ in 0..20 {
            let id = st.sample(&logits, &[]);
            assert!(id == 2 || id == 3, "top_k=2 returned {id}");
        }
    }

    #[test]
    fn json_constraint_accepts_complex_valid_and_rejects_invalid() {
        let valid = r#"{"name": "Alice \"A\" \u0041", "age": 30, "scores": [-1.5, 0, 2.3e+4, true, false, null, {}, []], "nested": {"ok": true}}"#;
        let mut fsm = JsonConstraint::new();
        // Feed in realistic multi-byte BPE-like chunks
        for chunk in valid.as_bytes().chunks(5) {
            assert!(fsm.can_accept(chunk), "rejected valid chunk {:?}", String::from_utf8_lossy(chunk));
            assert!(fsm.advance(chunk));
        }
        assert!(fsm.is_done());
        // Trailing newline allowed once done, trailing prose rejected
        assert!(fsm.can_accept(b"\n"));
        assert!(!fsm.can_accept(b" extra"));

        // Reject common LLM mistakes
        for bad in [
            "```json",
            "Sure! {",
            "[1, 2, 3]",
            "{a: 1}",
            "{\"a\": 1,}",
            "{\"a\": 01}",
            "{\"a\": 'hi'}",
            "{\"a\": \"\n\"}",
            "{\"a\": \"\\x20\"}",
            "{\"a\": 1}}",
        ] {
            let mut f = JsonConstraint::new();
            let ok = f.advance(bad.as_bytes()) && f.is_done();
            assert!(!ok, "incorrectly accepted invalid JSON: {bad:?}");
        }
    }

    #[test]
    fn sample_with_filter_forces_valid_json_start() {
        // Vocab: 0="```json", 1="Sure", 2="{", 3="{\"ok\": true}"
        let vocab: Vec<&[u8]> = vec![b"```json", b"Sure", b"{", b"{\"ok\": true}"];
        let logits = vec![10.0, 8.0, 2.0, 1.5];
        let mut fsm = JsonConstraint::new();
        let mut sg = Sampler::new(SamplingParams::greedy());
        let id = sg.sample_with_filter(&logits, &[], |i| fsm.can_accept(vocab[i as usize]));
        assert_eq!(id, 2, "must reject ```json and Sure, picking '{{'");
        assert!(fsm.advance(vocab[id as usize]));
    }
}
