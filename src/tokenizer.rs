//! Native GGUF BPE (GPT-2 / Qwen2 / Qwen3 / Llama-3) & SentencePiece/Gemma-4 tokenizer
//! with streaming UTF-8 decoding and built-in chat template formatting.
//!
//! Zero external tokenizer crates — reads `tokenizer.ggml.*` directly from any GGUF file.

use crate::gguf::{parse_tokenizer_data, TokenizerData};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    Gpt2Bpe,
    SpmBpe,
}

pub struct Tokenizer {
    pub arch: String,
    pub kind: TokenizerKind,
    pub pre: String,
    pub tokens: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), u32>,
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    /// Special/control tokens sorted by descending byte length for greedy atomic matching.
    pub specials: Vec<(String, u32)>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub unk_id: Option<u32>,
    pub add_bos: bool,
    pub add_space_prefix: bool,
    pub stop_ids: Vec<u32>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    decoded_vocab_cache: std::sync::OnceLock<Vec<Vec<u8>>>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    let mut extra: u32 = 256;
    for b in 0u32..256 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let ch = if printable {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(extra).unwrap();
            extra += 1;
            c
        };
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

impl Tokenizer {
    pub fn from_gguf<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let mut f = std::io::BufReader::new(File::open(path)?);
        let td = parse_tokenizer_data(&mut f)?;
        Ok(Self::from_data(td))
    }

    pub fn from_data(td: TokenizerData) -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let kind = if td.model == "gpt2" {
            TokenizerKind::Gpt2Bpe
        } else {
            TokenizerKind::SpmBpe
        };

        let mut token_to_id = HashMap::with_capacity(td.tokens.len());
        let mut specials = Vec::new();
        for (i, tok) in td.tokens.iter().enumerate() {
            let id = i as u32;
            token_to_id.entry(tok.clone()).or_insert(id);
            let tt = td.token_types.get(i).copied().unwrap_or(1);
            // GGUF token_type: 3 = CONTROL, 4 = USER_DEFINED (and explicit chat tokens)
            if (tt == 3 || tt == 4) && !tok.is_empty() {
                specials.push((tok.clone(), id));
            }
        }
        // Sort specials longest-first so `<|start_header_id|>` matches before shorter prefixes.
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merges = HashMap::with_capacity(td.merges.len());
        for (rank, line) in td.merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.entry((a.to_string(), b.to_string())).or_insert(rank as u32);
            }
        }

        let mut stop_ids = Vec::new();
        if let Some(eos) = td.eos_id {
            stop_ids.push(eos);
        }
        for s in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|endoftext|>",
            "<|end|>",
            "<|return|>",
            "<｜end▁of▁sentence｜>",
            "<turn|>",
            "<end_of_turn>",
            "<eos>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(s) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }

        let add_bos = td.add_bos.unwrap_or(kind == TokenizerKind::SpmBpe || td.arch == "llama");
        let add_space_prefix = td.add_space_prefix.unwrap_or(td.model == "llama");

        Self {
            arch: td.arch,
            kind,
            pre: td.pre,
            tokens: td.tokens,
            token_to_id,
            merges,
            scores: td.scores,
            token_types: td.token_types,
            specials,
            bos_id: td.bos_id,
            eos_id: td.eos_id,
            unk_id: td.unk_id,
            add_bos,
            add_space_prefix,
            stop_ids,
            byte_to_char,
            char_to_byte,
            decoded_vocab_cache: std::sync::OnceLock::new(),
        }
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    /// Lazily build and cache decoded raw bytes for every vocab ID (with stop/control tokens
    /// mapped to empty slices) for sub-millisecond constrained decoding (`--json` / `json_object`).
    pub fn decoded_vocab_bytes(&self) -> &[Vec<u8>] {
        self.decoded_vocab_cache.get_or_init(|| {
            let mut out = Vec::with_capacity(self.tokens.len());
            for id in 0..self.tokens.len() as u32 {
                if self.stop_ids.contains(&id) {
                    out.push(Vec::new());
                } else {
                    out.push(self.token_to_bytes(id, true));
                }
            }
            out
        })
    }

    /// Encode text into GGUF token IDs.
    /// - `add_bos`: prepend BOS token if model requires it (unless text already starts with BOS).
    /// - `parse_special`: recognize control/special tokens like `<|im_start|>`, `<|eot_id|>`, `<|turn>`.
    pub fn encode(&self, text: &str, add_bos: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos {
            if let Some(bos) = self.bos_id {
                let starts_with_bos = self
                    .tokens
                    .get(bos as usize)
                    .map(|s| parse_special && text.starts_with(s.as_str()))
                    .unwrap_or(false);
                if !starts_with_bos {
                    out.push(bos);
                }
            }
        }
        if text.is_empty() {
            return out;
        }

        if !parse_special || self.specials.is_empty() {
            self.encode_fragment(text, true, &mut out);
            return out;
        }

        // Split on special tokens greedily (longest match first).
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut seg_start = 0usize;
        let mut is_first_seg = true;
        while i < bytes.len() {
            // Fast skip: almost all special tokens start with '<' or '[' or '|'.
            let b = bytes[i];
            let mut matched: Option<(usize, u32)> = None;
            if b == b'<' || b == b'[' || b == b'|' {
                let rem = &text[i..];
                for (sp, id) in &self.specials {
                    if rem.starts_with(sp.as_str()) {
                        matched = Some((sp.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if i > seg_start {
                    self.encode_fragment(&text[seg_start..i], is_first_seg, &mut out);
                }
                out.push(id);
                i += len;
                seg_start = i;
                is_first_seg = false;
            } else {
                // Advance one UTF-8 char
                let ch = text[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
        if seg_start < text.len() {
            self.encode_fragment(&text[seg_start..], is_first_seg, &mut out);
        }
        out
    }

    fn encode_fragment(&self, text: &str, is_first: bool, out: &mut Vec<u32>) {
        match self.kind {
            TokenizerKind::Gpt2Bpe => {
                // o200k (gpt-oss / GPT-4o) has its own pre-tokenizer;
                // dispatch on the GGUF pre-tokenizer name.
                let pieces = if self.pre == "gpt-4o" {
                    pretokenize_o200k(text)
                } else {
                    let max_digits = if self.pre.contains("qwen") { 1 } else { 3 };
                    pretokenize_gpt2(text, max_digits)
                };
                for piece in pieces {
                    let mapped: String = piece.bytes().map(|b| self.byte_to_char[b as usize]).collect();
                    if let Some(&id) = self.token_to_id.get(&mapped) {
                        out.push(id);
                    } else {
                        self.bpe_merge_str(&mapped, out);
                    }
                }
            }
            TokenizerKind::SpmBpe => {
                let mut norm = String::with_capacity(text.len() + 4);
                if is_first && self.add_space_prefix && !text.starts_with(' ') {
                    norm.push('▁');
                }
                for ch in text.chars() {
                    if ch == ' ' {
                        norm.push('▁');
                    } else {
                        norm.push(ch);
                    }
                }
                if !self.merges.is_empty() {
                    self.bpe_merge_str(&norm, out);
                } else {
                    self.spm_score_merge(&norm, out);
                }
            }
        }
    }

    /// Priority-queue BPE merge (exact lowest merge rank first) over UTF-8 characters of `s`.
    fn bpe_merge_str(&self, s: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<String> = s.chars().map(|c| c.to_string()).collect();
        if syms.is_empty() {
            return;
        }
        let n = syms.len();
        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..n).map(|i| if i + 1 < n { (i + 1) as isize } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut ver = vec![0u32; n];

        let mut heap: BinaryHeap<Reverse<(u32, usize, u32, u32)>> = BinaryHeap::new();
        for i in 0..n.saturating_sub(1) {
            if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                heap.push(Reverse((rank, i, 0, 0)));
            }
        }

        while let Some(Reverse((_, left, vl, vr))) = heap.pop() {
            if !alive[left] || ver[left] != vl {
                continue;
            }
            let r_idx = next[left];
            if r_idx < 0 {
                continue;
            }
            let right = r_idx as usize;
            if !alive[right] || ver[right] != vr {
                continue;
            }
            // Merge `right` into `left`
            let r_str = std::mem::take(&mut syms[right]);
            syms[left].push_str(&r_str);
            alive[right] = false;
            ver[left] += 1;
            let nr = next[right];
            next[left] = nr;
            if nr >= 0 {
                prev[nr as usize] = left as isize;
            }
            // Enqueue newly formed pairs `(prev[left], left)` and `(left, next[left])`
            let pl = prev[left];
            if pl >= 0 {
                let p = pl as usize;
                if let Some(&rank) = self.merges.get(&(syms[p].clone(), syms[left].clone())) {
                    heap.push(Reverse((rank, p, ver[p], ver[left])));
                }
            }
            if nr >= 0 {
                let n_u = nr as usize;
                if let Some(&rank) = self.merges.get(&(syms[left].clone(), syms[n_u].clone())) {
                    heap.push(Reverse((rank, left, ver[left], ver[n_u])));
                }
            }
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let u = cur as usize;
            if alive[u] {
                self.emit_piece(&syms[u], out);
            }
            cur = next[u];
        }
    }

    /// SentencePiece score-based BPE fallback (when `merges` is empty, e.g., classic Llama-2/Mistral).
    fn spm_score_merge(&self, s: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<String> = s.chars().map(|c| c.to_string()).collect();
        if syms.is_empty() {
            return;
        }
        loop {
            let mut best_idx = None;
            let mut best_score = f32::NEG_INFINITY;
            for i in 0..syms.len().saturating_sub(1) {
                let merged = format!("{}{}", syms[i], syms[i + 1]);
                if let Some(&id) = self.token_to_id.get(&merged) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if sc > best_score {
                        best_score = sc;
                        best_idx = Some(i);
                    }
                }
            }
            if let Some(i) = best_idx {
                let r = syms.remove(i + 1);
                syms[i].push_str(&r);
            } else {
                break;
            }
        }
        for sym in syms {
            self.emit_piece(&sym, out);
        }
    }

    fn emit_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.token_to_id.get(piece) {
            out.push(id);
            return;
        }
        // Byte fallback (`<0xXX>` for SPM/Gemma, or single mapped bytes for GPT-2)
        for b in piece.as_bytes() {
            let hex = format!("<0x{b:02X}>");
            if let Some(&id) = self.token_to_id.get(&hex) {
                out.push(id);
            } else if let Some(&id) = self.token_to_id.get(&self.byte_to_char[*b as usize].to_string()) {
                out.push(id);
            } else if let Some(unk) = self.unk_id {
                out.push(unk);
            }
        }
    }

    /// Decode a single token ID into raw UTF-8 bytes (preserving multi-byte sequences cleanly).
    pub fn token_to_bytes(&self, id: u32, skip_special: bool) -> Vec<u8> {
        let idx = id as usize;
        let tok = match self.tokens.get(idx) {
            Some(t) => t,
            None => return Vec::new(),
        };
        let tt = self.token_types.get(idx).copied().unwrap_or(1);
        if skip_special && tt == 3 {
            return Vec::new();
        }
        // Handle `<0xXX>` byte fallback tokens (token_type == 6 or literal `<0x..>`)
        if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                return vec![b];
            }
        }
        match self.kind {
            TokenizerKind::Gpt2Bpe => {
                if tt == 3 || tt == 4 {
                    return tok.as_bytes().to_vec();
                }
                let mut bytes = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                bytes
            }
            TokenizerKind::SpmBpe => tok.replace('▁', " ").into_bytes(),
        }
    }

    /// Decode a sequence of token IDs into a clean UTF-8 String (zero mojibake).
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(&self.token_to_bytes(id, skip_special));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Format a chat conversation using the model architecture's native chat template.
    pub fn format_chat(&self, messages: &[ChatMessage], add_generation_prompt: bool, thinking: bool) -> String {
        let mut s = String::new();
        if self.token_to_id.contains_key("<｜User｜>") && self.token_to_id.contains_key("<｜Assistant｜>") {
            // DeepSeek-R1-Distill template (checked before qwen2/llama because distills retain base vocab)
            s.push_str("<｜begin▁of▁sentence｜>");
            for m in messages {
                match m.role.as_str() {
                    "system" => { s.push_str(&m.content); s.push('\n'); }
                    "assistant" => { s.push_str("<｜Assistant｜>"); s.push_str(&m.content); s.push_str("<｜end▁of▁sentence｜>"); }
                    _ => { s.push_str("<｜User｜>"); s.push_str(&m.content); }
                }
            }
            if add_generation_prompt {
                s.push_str("<｜Assistant｜>");
                if thinking && self.token_to_id.contains_key("<think>") {
                    s.push_str("<think>\n");
                }
            }
        } else if self.arch == "qwen3" || self.arch == "qwen2" || self.token_to_id.contains_key("<|im_start|>") {
            for m in messages {
                s.push_str("<|im_start|>");
                s.push_str(&m.role);
                s.push('\n');
                s.push_str(&m.content);
                s.push_str("<|im_end|>\n");
            }
            if add_generation_prompt {
                s.push_str("<|im_start|>assistant\n");
                if matches!(self.arch.as_str(), "qwen3" | "qwen3moe" | "qwen3vl" | "qwen4exp")
                    && !thinking
                    && self.token_to_id.contains_key("<think>")
                {
                    s.push_str("<think>\n\n</think>\n\n");
                }
            }
        } else if self.token_to_id.contains_key("<|start_header_id|>") {
            // Llama-3 / Llama-3.2 Instruct template
            s.push_str("<|begin_of_text|>");
            for m in messages {
                s.push_str("<|start_header_id|>");
                s.push_str(&m.role);
                s.push_str("<|end_header_id|>\n\n");
                s.push_str(&m.content);
                s.push_str("<|eot_id|>");
            }
            if add_generation_prompt {
                s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        } else if self.arch == "gemma4" && self.token_to_id.contains_key("<|turn>") {
            s.push_str("<bos>");
            for m in messages {
                let role = if m.role == "assistant" { "model" } else { m.role.as_str() };
                s.push_str("<|turn>");
                s.push_str(role);
                s.push('\n');
                s.push_str(&m.content);
                s.push_str("<turn|>\n");
            }
            if add_generation_prompt {
                s.push_str("<|turn>model\n");
                if !thinking && self.token_to_id.contains_key("<|channel>") && self.token_to_id.contains_key("<channel|>") {
                    s.push_str("<|channel>thought\n<channel|>");
                }
            }
        } else if self.token_to_id.contains_key("<|user|>") && self.token_to_id.contains_key("<|end|>") {
            // Phi-3 / Phi-3.5 / Phi-4-mini Instruct template
            for m in messages {
                match m.role.as_str() {
                    "system" => { s.push_str("<|system|>"); s.push_str(&m.content); s.push_str("<|end|>"); }
                    "assistant" => { s.push_str("<|assistant|>"); s.push_str(&m.content); s.push_str("<|end|>"); }
                    _ => { s.push_str("<|user|>"); s.push_str(&m.content); s.push_str("<|end|>"); }
                }
            }
            if add_generation_prompt {
                s.push_str("<|assistant|>");
            }
        } else if self.token_to_id.contains_key("[INST]") && self.token_to_id.contains_key("[/INST]") {
            // Mistral / Mixtral Instruct template
            let mut sys_prefix = String::new();
            for m in messages {
                match m.role.as_str() {
                    "system" => {
                        if !sys_prefix.is_empty() { sys_prefix.push('\n'); }
                        sys_prefix.push_str(&m.content);
                    }
                    "assistant" => { s.push_str(&m.content); s.push_str("</s>"); }
                    _ => {
                        s.push_str("[INST] ");
                        if !sys_prefix.is_empty() {
                            s.push_str(&sys_prefix);
                            s.push_str("\n\n");
                            sys_prefix.clear();
                        }
                        s.push_str(&m.content);
                        s.push_str(" [/INST]");
                    }
                }
            }
        } else if self.token_to_id.contains_key("<start_of_turn>") {
            // Gemma-2 / Gemma-3 Instruct template
            if self.token_to_id.contains_key("<bos>") {
                s.push_str("<bos>");
            }
            let mut sys_prefix = String::new();
            for m in messages {
                if m.role == "system" {
                    if !sys_prefix.is_empty() { sys_prefix.push('\n'); }
                    sys_prefix.push_str(&m.content);
                    continue;
                }
                let role = if m.role == "assistant" { "model" } else { "user" };
                s.push_str("<start_of_turn>");
                s.push_str(role);
                s.push('\n');
                if role == "user" && !sys_prefix.is_empty() {
                    s.push_str(&sys_prefix);
                    s.push_str("\n\n");
                    sys_prefix.clear();
                }
                s.push_str(&m.content);
                s.push_str("<end_of_turn>\n");
            }
            if add_generation_prompt {
                s.push_str("<start_of_turn>model\n");
            }
        } else {
            for m in messages {
                s.push_str(&m.role);
                s.push_str(": ");
                s.push_str(&m.content);
                s.push('\n');
            }
            if add_generation_prompt {
                s.push_str("assistant: ");
            }
        }
        s
    }
}

/// Stateful streaming UTF-8 decoder: buffers partial multi-byte UTF-8 sequences across tokens.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32, skip_special: bool) -> String {
        self.pending.extend_from_slice(&tok.token_to_bytes(id, skip_special));
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(unsafe { std::str::from_utf8_unchecked(&self.pending[..valid_up_to]) });
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(bad_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..bad_len);
                    } else {
                        // Incomplete trailing UTF-8 sequence — wait for next token!
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Parsed OpenAI-compatible function tool call extracted from assistant output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    /// Valid JSON-serialized string of arguments (OpenAI `function.arguments` contract).
    pub arguments: String,
}

/// Extract declared function names from OpenAI `tools` JSON definitions.
pub fn tool_names_from_defs(tools: &[serde_json::Value]) -> Vec<String> {
    let mut names = Vec::new();
    for t in tools {
        if let Some(n) = t
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
            .or_else(|| t.get("name").and_then(|v| v.as_str()))
        {
            if !n.is_empty() {
                names.push(n.to_string());
            }
        }
    }
    names
}

/// Inject OpenAI `tools` definitions into chat messages using standard `<tools>`/`<tool_call>`
/// instructions understood natively by Qwen2/3, Llama-3, Mistral, and Gemma-4.
pub fn inject_tools_prompt(messages: &[ChatMessage], tools: &[serde_json::Value]) -> Vec<ChatMessage> {
    if tools.is_empty() {
        return messages.to_vec();
    }
    let mut block = String::from(
        "You may call one or more functions to assist with the user query.\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    for t in tools {
        block.push_str(&t.to_string());
        block.push('\n');
    }
    block.push_str(
        "</tools>\n\
         For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n\
         {\"name\": \"<function-name>\", \"arguments\": <args-json-object>}\n\
         </tool_call>",
    );

    let mut out = messages.to_vec();
    if let Some(first) = out.first_mut() {
        if first.role == "system" {
            if !first.content.is_empty() {
                first.content.push_str("\n\n");
            }
            first.content.push_str(&block);
            return out;
        }
    }
    out.insert(0, ChatMessage { role: "system".into(), content: block });
    out
}

fn parse_single_tool_json(
    raw: &str,
    allowed_names: &[String],
    require_allowed: bool,
    call_id: String,
) -> Option<ParsedToolCall> {
    let v: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let obj = v.as_object()?;
    let name = obj.get("name")?.as_str()?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    if require_allowed && !allowed_names.is_empty() && !allowed_names.iter().any(|n| n == &name) {
        return None;
    }
    let args_val = obj.get("arguments").or_else(|| obj.get("parameters"));
    let arguments = match args_val {
        Some(serde_json::Value::String(s)) => {
            // Preserve valid JSON string; wrap bare string only if needed
            if serde_json::from_str::<serde_json::Value>(s).is_ok() {
                s.clone()
            } else {
                serde_json::Value::String(s.clone()).to_string()
            }
        }
        Some(other) => other.to_string(),
        None => "{}".to_string(),
    };
    Some(ParsedToolCall { id: call_id, name, arguments })
}

/// Parse `<tool_call>...</tool_call>` blocks (or a bare matching tool JSON object when tools are
/// enabled) out of assistant text. Returns `(remaining_prose, parsed_tool_calls)`.
pub fn parse_tool_calls(
    text: &str,
    allowed_names: &[String],
    id_prefix: &str,
) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut prose = String::new();
    let mut rest = text;

    while let Some(start) = rest.find("<tool_call>") {
        prose.push_str(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        let (inner, next_rest) = if let Some(end) = after_open.find("</tool_call>") {
            (&after_open[..end], &after_open[end + "</tool_call>".len()..])
        } else {
            (after_open, "")
        };
        let cid = format!("{id_prefix}_{}", calls.len());
        if let Some(tc) = parse_single_tool_json(inner, allowed_names, false, cid) {
            calls.push(tc);
        } else {
            // Keep unparseable text in prose so nothing is silently lost.
            prose.push_str(&rest[start..rest.len() - next_rest.len()]);
        }
        rest = next_rest;
    }
    prose.push_str(rest);

    if calls.is_empty() && !allowed_names.is_empty() {
        let trimmed = text.trim();
        let candidate = if trimmed.starts_with("```") && trimmed.ends_with("```") {
            let inner = trimmed.trim_start_matches("```");
            let inner = inner.strip_prefix("json").unwrap_or(inner);
            inner.trim_end_matches("```").trim()
        } else {
            trimmed
        };
        let cid = format!("{id_prefix}_0");
        if let Some(tc) = parse_single_tool_json(candidate, allowed_names, true, cid) {
            calls.push(tc);
            return (String::new(), calls);
        }
    }

    (prose.trim().to_string(), calls)
}

/// Exact zero-dependency GPT-2 / Llama-3 / Qwen2 pre-tokenizer implementing:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,D}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_gpt2(text: &str, max_digits: usize) -> Vec<&str> {
    let mut pieces = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0usize;

    let slice = |a: usize, b: usize| -> &str {
        let start = chars[a].0;
        let end = if b < n { chars[b].0 } else { text.len() };
        &text[start..end]
    };

    while i < n {
        let c = chars[i].1;
        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            let c2 = if i + 2 < n { Some(chars[i + 2].1.to_ascii_lowercase()) } else { None };
            if matches!((c1, c2), ('r', Some('e')) | ('v', Some('e')) | ('l', Some('l'))) {
                pieces.push(slice(i, i + 3));
                i += 3;
                continue;
            }
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                pieces.push(slice(i, i + 2));
                i += 2;
                continue;
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if c.is_alphabetic() {
            let mut j = i + 1;
            while j < n && chars[j].1.is_alphabetic() { j += 1; }
            pieces.push(slice(i, j));
            i = j;
            continue;
        }
        if c != '\r' && c != '\n' && !c.is_numeric() && i + 1 < n && chars[i + 1].1.is_alphabetic() {
            let mut j = i + 2;
            while j < n && chars[j].1.is_alphabetic() { j += 1; }
            pieces.push(slice(i, j));
            i = j;
            continue;
        }
        // 3. \p{N}{1,max_digits}
        if c.is_numeric() {
            let mut j = i + 1;
            while j < n && j - i < max_digits && chars[j].1.is_numeric() { j += 1; }
            pieces.push(slice(i, j));
            i = j;
            continue;
        }
        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let is_punct = |ch: char| !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric();
        if is_punct(c) || (c == ' ' && i + 1 < n && is_punct(chars[i + 1].1)) {
            let mut j = if c == ' ' { i + 2 } else { i + 1 };
            while j < n && is_punct(chars[j].1) { j += 1; }
            while j < n && (chars[j].1 == '\r' || chars[j].1 == '\n') { j += 1; }
            pieces.push(slice(i, j));
            i = j;
            continue;
        }
        // 5. \s*[\r\n]+
        if c.is_whitespace() {
            // Check if this whitespace run contains a newline
            let mut j = i;
            let mut last_nl = None;
            while j < n && chars[j].1.is_whitespace() {
                if chars[j].1 == '\r' || chars[j].1 == '\n' {
                    last_nl = Some(j);
                }
                j += 1;
            }
            if let Some(nl) = last_nl {
                pieces.push(slice(i, nl + 1));
                i = nl + 1;
                continue;
            }
            // 6. \s+(?!\S): if followed by non-whitespace and run length > 1, leave last space!
            if j < n && j - i > 1 {
                pieces.push(slice(i, j - 1));
                i = j - 1;
                continue;
            }
            // 7. \s+
            pieces.push(slice(i, j));
            i = j;
            continue;
        }
        // Fallback single char
        pieces.push(slice(i, i + 1));
        i += 1;
    }
    pieces
}

/// o200k pre-tokenizer (GPT-4o / gpt-oss), mirroring llama.cpp's
/// LLAMA_VOCAB_PRE_TYPE_GPT4O regex:
/// `[^\r\n\p{L}\p{N}]? A* B+ (contr)? | [^\r\n\p{L}\p{N}]? A+ B* (contr)?
///  | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+`
/// where class A = (\p{L}|\p{M}) and NOT a-z, class B = (\p{L}|\p{M})
/// and NOT A-Z, and (contr) = `'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]`
/// ATTACHED to the word piece (unlike GPT-2, where it splits off).
/// The A*/B+ alternation reduces to: scan the letter run; if it
/// contains a B-only char (a-z), the piece ends at the end of the
/// B-run starting at the first such char. If the whole run is
/// A-class, A* backtracks to the LAST B-class (both-class) char and
/// the piece ends at the end of the B-run starting there ("ZÜRICH"
/// -> "ZÜ" + "RICH"); if no char is B-class at all, the A+ B*
/// alternative takes the whole run ("NASA").
fn pretokenize_o200k(text: &str) -> Vec<&str> {
    fn is_mark(c: char) -> bool {
        matches!(c,
            '\u{0300}'..='\u{036f}' | '\u{0483}'..='\u{0489}' | '\u{0591}'..='\u{05bd}'
            | '\u{0610}'..='\u{061a}' | '\u{064b}'..='\u{065f}' | '\u{0670}'..='\u{0670}'
            | '\u{06d6}'..='\u{06dc}' | '\u{0e31}'..='\u{0e31}' | '\u{0e34}'..='\u{0e3a}'
            | '\u{0e47}'..='\u{0e4e}' | '\u{1ab0}'..='\u{1aff}' | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}' | '\u{3099}'..='\u{309a}' | '\u{fe20}'..='\u{fe2f}')
    }
    let is_lm = |c: char| c.is_alphabetic() || is_mark(c);
    let is_a = |c: char| is_lm(c) && !c.is_ascii_lowercase();
    let is_b = |c: char| is_lm(c) && !c.is_ascii_uppercase();

    let mut pieces = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0usize;

    let slice = |a: usize, b: usize| -> &str {
        let start = chars[a].0;
        let end = if b < n { chars[b].0 } else { text.len() };
        &text[start..end]
    };

    while i < n {
        let c = chars[i].1;
        // 1. Word: optional single prefix char [^\r\n\p{L}\p{N}] then a
        // letter/mark run, then an optional attached contraction.
        let word_start = if is_lm(c) {
            Some(i)
        } else if c != '\r' && c != '\n' && !c.is_numeric() && i + 1 < n && is_lm(chars[i + 1].1) {
            Some(i + 1)
        } else {
            None
        };
        if let Some(mut j) = word_start {
            // Letter run [j0, run_end).
            let j0 = j;
            let mut run_end = j;
            while run_end < n && is_lm(chars[run_end].1) {
                run_end += 1;
            }
            // First not-A char inside the run (a B-only char, a-z):
            // the piece ends at the end of the B-run starting there.
            let mut p = j0;
            while p < run_end && is_a(chars[p].1) {
                p += 1;
            }
            if p < run_end {
                let mut q = p;
                while q < run_end && is_b(chars[q].1) {
                    q += 1;
                }
                j = q;
            } else {
                // Whole run is A-class: A* backtracks to the last
                // B-class char; without one, A+ B* takes the full run.
                let mut end = run_end;
                let mut s = run_end;
                while s > j0 {
                    s -= 1;
                    if is_b(chars[s].1) {
                        let mut q = s;
                        while q < run_end && is_b(chars[q].1) {
                            q += 1;
                        }
                        end = q;
                        break;
                    }
                }
                j = end;
            }
            // Optional contraction, attached.
            if j < n && chars[j].1 == '\'' && j + 1 < n {
                let c1 = chars[j + 1].1;
                let c2 = if j + 2 < n { Some(chars[j + 2].1) } else { None };
                if matches!((c1, c2), ('r' | 'R', Some('e' | 'E')) | ('v' | 'V', Some('e' | 'E')) | ('l' | 'L', Some('l' | 'L'))) {
                    j += 3;
                } else if matches!(c1, 's' | 'S' | 't' | 'T' | 'm' | 'M' | 'd' | 'D') {
                    j += 2;
                }
            }
            pieces.push(slice(i, j));
            i = j;
            continue;
        }
        // 2. \p{N}{1,3}
        if c.is_numeric() {
            let mut j = i + 1;
            while j < n && j - i < 3 && chars[j].1.is_numeric() {
                j += 1;
            }
            pieces.push(slice(i, j));
            i = j;
            continue;
        }
        // 3.  ?[^\s\p{L}\p{N}]+[\r\n/]*
        let is_punct = |ch: char| !ch.is_whitespace() && !is_lm(ch) && !ch.is_numeric();
        if is_punct(c) || (c == ' ' && i + 1 < n && is_punct(chars[i + 1].1)) {
            let mut j = if c == ' ' { i + 2 } else { i + 1 };
            while j < n && is_punct(chars[j].1) {
                j += 1;
            }
            while j < n && matches!(chars[j].1, '\r' | '\n' | '/') {
                j += 1;
            }
            pieces.push(slice(i, j));
            i = j;
            continue;
        }
        // 4. \s*[\r\n]+ | \s+(?!\S) | \s+  (same shape as the GPT-2 splitter)
        if c.is_whitespace() {
            let mut j = i;
            let mut last_nl = None;
            while j < n && chars[j].1.is_whitespace() {
                if chars[j].1 == '\r' || chars[j].1 == '\n' {
                    last_nl = Some(j);
                }
                j += 1;
            }
            if let Some(nl) = last_nl {
                pieces.push(slice(i, nl + 1));
                i = nl + 1;
                continue;
            }
            if j < n && j - i > 1 {
                pieces.push(slice(i, j - 1));
                i = j - 1;
                continue;
            }
            pieces.push(slice(i, j));
            i = j;
            continue;
        }
        // Fallback single char.
        pieces.push(slice(i, i + 1));
        i += 1;
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn o200k_pretokenizer_cases() {
        assert_eq!(
            pretokenize_o200k("The capital of France is"),
            vec!["The", " capital", " of", " France", " is"]
        );
        // Case-run splitting: A* B+ / A+ B* alternation.
        assert_eq!(pretokenize_o200k("McDonald's"), vec!["Mc", "Donald's"]);
        assert_eq!(pretokenize_o200k("NASA"), vec!["NASA"]);
        // All-A run with a both-class char: A* backtracks onto it.
        assert_eq!(pretokenize_o200k("ZÜRICH"), vec!["ZÜ", "RICH"]);
        assert_eq!(pretokenize_o200k("Æthelstan"), vec!["Æthelstan"]);
        assert_eq!(pretokenize_o200k("HELLOworld"), vec!["HELLOworld"]);
        assert_eq!(pretokenize_o200k("helloWORLD"), vec!["hello", "WORLD"]);
        // Contractions attach to the word piece.
        assert_eq!(pretokenize_o200k("don't can't we've"), vec!["don't", " can't", " we've"]);
        // Digits group by 1-3.
        assert_eq!(pretokenize_o200k("abc1234567"), vec!["abc", "123", "456", "7"]);
        assert_eq!(pretokenize_o200k("3.14159"), vec!["3", ".", "141", "59"]);
        // Punctuation with the [\r\n/]* tail and prefix-attached words.
        assert_eq!(pretokenize_o200k("Hello, world!"), vec!["Hello", ",", " world", "!"]);
        assert_eq!(pretokenize_o200k("a/b"), vec!["a", "/b"]);
        // Whitespace/newline handling.
        assert_eq!(pretokenize_o200k("one\n\ntwo  three"), vec!["one", "\n\n", "two", " ", " three"]);
    }

    #[test]
    fn gpt2_pretokenizer_basic() {
        let p = pretokenize_gpt2("The capital of France is: 12345!\n\n  hello's", 3);
        assert_eq!(p, vec!["The", " capital", " of", " France", " is", ":", " ", "123", "45", "!\n\n", " ", " hello", "'s"]);
        let q = pretokenize_gpt2("12345", 1);
        assert_eq!(q, vec!["1", "2", "3", "4", "5"]);
    }

    #[test]
    fn stream_decoder_handles_split_utf8() {
        let (b2c, c2b) = build_gpt2_byte_maps();
        // UTF-8 bytes of 'í' = [0xC3, 0xAD]
        let t0 = b2c[0xC3].to_string();
        let t1 = b2c[0xAD].to_string();
        let td = TokenizerData {
            arch: "qwen3".into(),
            model: "gpt2".into(),
            tokens: vec![t0, t1],
            ..Default::default()
        };
        let tok = Tokenizer::from_data(td);
        let mut sd = StreamDecoder::default();
        assert_eq!(sd.push(&tok, 0, true), "");
        assert_eq!(sd.push(&tok, 1, true), "í");
        assert_eq!(sd.flush(), "");
        let _ = c2b;
    }

    #[test]
    fn tools_prompt_injection_and_parsing() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        })];
        let msgs = vec![ChatMessage { role: "user".into(), content: "Weather in Tokyo?".into() }];
        let injected = inject_tools_prompt(&msgs, &tools);
        assert_eq!(injected.len(), 2);
        assert_eq!(injected[0].role, "system");
        assert!(injected[0].content.contains("<tools>"));
        assert!(injected[0].content.contains("get_weather"));

        let names = tool_names_from_defs(&tools);
        assert_eq!(names, vec!["get_weather"]);

        // 1. Standard <tool_call> block with prose
        let raw = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>";
        let (prose, calls) = parse_tool_calls(raw, &names, "call_test");
        assert_eq!(prose, "Let me check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_test_0");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Tokyo"}"#);

        // 2. Bare JSON fallback with Llama-style "parameters" key
        let bare = r#"{"name": "get_weather", "parameters": {"city": "Paris"}}"#;
        let (prose2, calls2) = parse_tool_calls(bare, &names, "call_bare");
        assert_eq!(prose2, "");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "get_weather");
        assert_eq!(calls2[0].arguments, r#"{"city":"Paris"}"#);

        // 3. Normal non-tool response stays untouched
        let plain = "The sky is blue.";
        let (prose3, calls3) = parse_tool_calls(plain, &names, "call_plain");
        assert_eq!(prose3, plain);
        assert!(calls3.is_empty());
    }

    #[test]
    fn chat_templates_multi_family() {
        let msgs = vec![
            ChatMessage { role: "system".into(), content: "Be concise.".into() },
            ChatMessage { role: "user".into(), content: "Hi".into() },
        ];

        // Phi-3 / Phi-4-mini
        let phi = Tokenizer::from_data(TokenizerData {
            arch: "phi3".into(),
            model: "gpt2".into(),
            tokens: vec!["<|system|>".into(), "<|user|>".into(), "<|assistant|>".into(), "<|end|>".into()],
            ..Default::default()
        });
        let phi_s = phi.format_chat(&msgs, true, false);
        assert_eq!(phi_s, "<|system|>Be concise.<|end|><|user|>Hi<|end|><|assistant|>");
        assert!(phi.stop_ids.contains(&3));

        // DeepSeek-R1 Distill on qwen2 base (must take priority over <|im_start|>!)
        let ds = Tokenizer::from_data(TokenizerData {
            arch: "qwen2".into(),
            model: "gpt2".into(),
            tokens: vec![
                "<|im_start|>".into(),
                "<｜begin▁of▁sentence｜>".into(),
                "<｜User｜>".into(),
                "<｜Assistant｜>".into(),
                "<｜end▁of▁sentence｜>".into(),
                "<think>".into(),
            ],
            ..Default::default()
        });
        let ds_s = ds.format_chat(&msgs, true, true);
        assert!(ds_s.contains("<｜User｜>Hi<｜Assistant｜><think>\n"));
        assert!(ds.stop_ids.contains(&4));

        // Mistral Instruct
        let mist = Tokenizer::from_data(TokenizerData {
            arch: "llama".into(),
            model: "llama".into(),
            tokens: vec!["[INST]".into(), "[/INST]".into(), "</s>".into()],
            ..Default::default()
        });
        let mist_s = mist.format_chat(&msgs, true, false);
        assert_eq!(mist_s, "[INST] Be concise.\n\nHi [/INST]");

        // Gemma-2 / Gemma-3
        let g3 = Tokenizer::from_data(TokenizerData {
            arch: "gemma3".into(),
            model: "llama".into(),
            tokens: vec!["<start_of_turn>".into(), "<end_of_turn>".into()],
            ..Default::default()
        });
        let g3_s = g3.format_chat(&msgs, true, false);
        assert_eq!(g3_s, "<start_of_turn>user\nBe concise.\n\nHi<end_of_turn>\n<start_of_turn>model\n");
    }
}
