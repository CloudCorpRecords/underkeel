//! Minimal C FFI for embedding Underkeel Metal inference directly in iOS (Swift).

use crate::core::KvFmt;
use crate::engine::{GenerateOptions, UnderkeelEngine};
use crate::sampler::SamplingParams;
use crate::tokenizer::ChatMessage;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

pub struct UnderkeelHandle {
    engine: UnderkeelEngine,
}

type TokenCallback = extern "C" fn(ctx: *mut c_void, chunk: *const c_char) -> c_int;

fn c_str_opt(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p).to_str().ok().map(|s| s.to_string()) }
}

/// Load a GGUF model with Q8_0 KV cache (3.6x RAM savings for iOS) and given max context.
/// On error, writes a heap-allocated error string into `*err_out` (free with `underkeel_ios_free_str`)
/// and returns null.
#[no_mangle]
pub extern "C" fn underkeel_ios_load(
    model_path: *const c_char,
    model_name: *const c_char,
    max_ctx: u32,
    err_out: *mut *mut c_char,
) -> *mut UnderkeelHandle {
    let path = match c_str_opt(model_path) {
        Some(s) if !s.is_empty() => s,
        _ => {
            write_err(err_out, "empty model path");
            return ptr::null_mut();
        }
    };
    let name = c_str_opt(model_name).unwrap_or_else(|| "local".to_string());
    let ctx = (max_ctx as usize).clamp(1024, 32768);
    match UnderkeelEngine::load_with_kv(&path, &name, ctx, KvFmt::Q8_0) {
        Ok(engine) => Box::into_raw(Box::new(UnderkeelHandle { engine })),
        Err(e) => {
            write_err(err_out, &format!("Underkeel load failed: {e}"));
            ptr::null_mut()
        }
    }
}

/// Run a streaming chat turn.
/// `messages_json` is a JSON array of `[{"role":"user"|"assistant"|"system","content":"..."}]`.
/// Calls `cb(ctx, chunk)` for each decoded text chunk.
/// Returns a heap-allocated JSON stats summary `{"prompt_tokens":..,"generated_tokens":..,"decode_s":..,"text":..}`
/// (free with `underkeel_ios_free_str`).
#[no_mangle]
pub extern "C" fn underkeel_ios_chat_stream(
    handle: *mut UnderkeelHandle,
    messages_json: *const c_char,
    max_tokens: u32,
    temp: f32,
    thinking: c_int,
    cb: Option<TokenCallback>,
    ctx: *mut c_void,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_str(r#"{"error":"null handle"}"#);
    }
    let h = unsafe { &mut *handle };
    let raw = c_str_opt(messages_json).unwrap_or_else(|| "[]".to_string());
    let parsed: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => return to_c_str(&serde_json::json!({"error": format!("bad messages json: {e}")}).to_string()),
    };
    let mut msgs = Vec::new();
    if let Some(arr) = parsed.as_array() {
        for item in arr {
            let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let content = item.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            msgs.push(ChatMessage { role, content });
        }
    }

    let mut sampling = if temp <= 0.01 {
        SamplingParams::greedy()
    } else {
        SamplingParams {
            temperature: temp,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.08,
            ..SamplingParams::greedy()
        }
    };
    sampling.repeat_penalty = 1.08;

    let opts = GenerateOptions {
        max_tokens: (max_tokens as usize).clamp(32, 4096),
        sampling,
        thinking: thinking != 0,
        auto_compact: true,
        ..GenerateOptions::default()
    };

    let report = h.engine.chat_stream(&msgs, &opts, |chunk: &str| {
        if let Some(f) = cb {
            if let Ok(cs) = CString::new(chunk) {
                return f(ctx, cs.as_ptr()) != 0;
            }
        }
        true
    });

    let tok_s = if report.decode_s > 0.001 {
        report.generated_tokens as f64 / report.decode_s
    } else {
        0.0
    };
    let out = serde_json::json!({
        "text": report.text,
        "prompt_tokens": report.prompt_tokens,
        "generated_tokens": report.generated_tokens,
        "prefill_s": report.prefill_s,
        "decode_s": report.decode_s,
        "tok_s": tok_s,
        "finish_reason": report.finish_reason,
    });
    to_c_str(&out.to_string())
}

#[no_mangle]
pub extern "C" fn underkeel_ios_reset(handle: *mut UnderkeelHandle) {
    if !handle.is_null() {
        unsafe { (*handle).engine.reset() };
    }
}

#[no_mangle]
pub extern "C" fn underkeel_ios_free(handle: *mut UnderkeelHandle) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)) };
    }
}

#[no_mangle]
pub extern "C" fn underkeel_ios_free_str(s: *mut c_char) {
    if !s.is_null() {
        unsafe { drop(CString::from_raw(s)) };
    }
}

fn to_c_str(s: &str) -> *mut c_char {
    CString::new(s).unwrap_or_else(|_| CString::new("").unwrap()).into_raw()
}

fn write_err(err_out: *mut *mut c_char, msg: &str) {
    if !err_out.is_null() {
        unsafe { *err_out = to_c_str(msg) };
    }
}
