//! Zero-dependency OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`)
//! & Ollama-compatible (`/api/chat`, `/api/generate`, `/api/tags`) HTTP/1.1 streaming server.
//!
//! Uses `std::net::TcpListener` + `serde_json` with automatic hot-model caching and
//! multi-turn KV prefix cache reuse across requests.

use crate::engine::{GenerateOptions, UnderkeelEngine};
use crate::registry::{list_local_models, resolve_local};
use crate::sampler::SamplingParams;
use crate::tokenizer::{inject_tools_prompt, parse_tool_calls, tool_names_from_defs, ChatMessage};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

struct ServerState {
    engine: Option<UnderkeelEngine>,
    max_ctx: usize,
    ngram_k: Option<usize>,
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn ensure_model<'a>(state: &'a mut ServerState, requested: &str) -> Result<&'a mut UnderkeelEngine, String> {
    let want = if requested.is_empty() {
        if let Some(ref eng) = state.engine {
            eng.model_name.clone()
        } else {
            list_local_models()
                .first()
                .map(|m| m.name.clone())
                .ok_or_else(|| "No local GGUF models found. Run `underkeel pull qwen3:8b` first.".to_string())?
        }
    } else {
        requested.to_string()
    };

    let need_load = match &state.engine {
        Some(eng) => !eng.model_name.eq_ignore_ascii_case(&want) && eng.model_path.to_string_lossy() != want,
        None => true,
    };
    if need_load {
        let path = resolve_local(&want)
            .ok_or_else(|| format!("Model '{want}' not found locally. Run `underkeel pull {want}` or pass a .gguf path."))?;
        eprintln!("[underkeel] loading model '{want}' from {}", path.display());
        let eng = UnderkeelEngine::load(&path, &want, state.max_ctx)
            .map_err(|e| format!("Failed to load model '{want}': {e}"))?;
        state.engine = Some(eng);
    }
    Ok(state.engine.as_mut().unwrap())
}

fn write_json(stream: &mut TcpStream, status: &str, body: &Value) {
    let payload = body.to_string();
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_sse_headers(stream: &mut TcpStream, content_type: &str) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_chunk(stream: &mut TcpStream, data: &[u8]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    write!(stream, "{:x}\r\n", data.len())?;
    stream.write_all(data)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn end_chunks(stream: &mut TcpStream) {
    let _ = stream.write_all(b"0\r\n\r\n");
    let _ = stream.flush();
}

fn parse_opts(req: &Value, default_ngram: Option<usize>) -> GenerateOptions {
    let max_tokens = req
        .get("max_tokens")
        .or_else(|| req.get("max_completion_tokens"))
        .or_else(|| req.get("options").and_then(|o| o.get("num_predict")))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(512);
    let temperature = req
        .get("temperature")
        .or_else(|| req.get("options").and_then(|o| o.get("temperature")))
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.0);
    let top_p = req
        .get("top_p")
        .or_else(|| req.get("options").and_then(|o| o.get("top_p")))
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.95);
    let top_k = req
        .get("top_k")
        .or_else(|| req.get("options").and_then(|o| o.get("top_k")))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(40);
    let min_p = req
        .get("min_p")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.05);
    let repeat_penalty = req
        .get("repeat_penalty")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(1.0);
    let seed = req
        .get("seed")
        .and_then(|v| v.as_u64())
        .unwrap_or_else(unix_ts);
    let thinking = req.get("thinking").and_then(|v| v.as_bool()).unwrap_or(false);
    let mut stop_strings = Vec::new();
    if let Some(st) = req.get("stop") {
        if let Some(s) = st.as_str() {
            stop_strings.push(s.to_string());
        } else if let Some(arr) = st.as_array() {
            for v in arr {
                if let Some(s) = v.as_str() {
                    stop_strings.push(s.to_string());
                }
            }
        }
    }
    let default_compact = std::env::var("UNDERKEEL_AUTO_COMPACT")
        .map(|v| v != "0" && v != "off")
        .unwrap_or(false);
    let auto_compact = req
        .get("auto_compact")
        .and_then(|v| v.as_bool())
        .unwrap_or(default_compact);
    let rf_type = req
        .get("response_format")
        .and_then(|rf| rf.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let json_mode = matches!(rf_type, "json_object" | "json_schema")
        || req.get("format").and_then(|v| v.as_str()) == Some("json");
    GenerateOptions {
        max_tokens,
        sampling: SamplingParams {
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            repeat_last_n: 64,
            seed,
        },
        thinking,
        ngram_k: default_ngram,
        stop_strings,
        auto_compact,
        json_mode,
    }
}

fn parse_messages(req: &Value) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(arr) = req.get("messages").and_then(|v| v.as_array()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let mut content = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            // Reconstruct assistant tool_calls history for multi-turn agent loops
            if role == "assistant" {
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        if let Some(f) = tc.get("function") {
                            let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            let args_raw = f.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                            let args_val: Value =
                                serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
                            if !content.is_empty() {
                                content.push('\n');
                            }
                            content.push_str(&format!(
                                "<tool_call>\n{}\n</tool_call>",
                                json!({"name": name, "arguments": args_val})
                            ));
                        }
                    }
                }
            } else if role == "tool" {
                let tname = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
                if !content.contains("<tool_response>") {
                    if tname.is_empty() {
                        content = format!("<tool_response>\n{content}\n</tool_response>");
                    } else {
                        content = format!("<tool_response name=\"{tname}\">\n{content}\n</tool_response>");
                    }
                }
            }
            out.push(ChatMessage { role, content });
        }
    }
    // If response_format specifies a json_schema, append a concise schema hint to the system message.
    if let Some(schema) = req
        .get("response_format")
        .and_then(|rf| rf.get("json_schema"))
        .and_then(|js| js.get("schema"))
    {
        let hint = format!(
            "Respond strictly with a single valid JSON object conforming to this JSON schema:\n{}",
            schema
        );
        if let Some(first) = out.first_mut() {
            if first.role == "system" {
                if !first.content.is_empty() {
                    first.content.push_str("\n\n");
                }
                first.content.push_str(&hint);
                return out;
            }
        }
        out.insert(0, ChatMessage { role: "system".into(), content: hint });
    }
    out
}

/// Find the longest suffix of `s` that is a proper prefix of `tag`.
fn pending_tag_prefix_len(s: &str, tag: &str) -> usize {
    let max_k = s.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if s.is_char_boundary(s.len() - k) && &s[s.len() - k..] == &tag[..k] {
            return k;
        }
    }
    0
}

fn handle_client(mut stream: TcpStream, state: Arc<Mutex<ServerState>>) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body_bytes).is_err() {
        write_json(&mut stream, "400 Bad Request", &json!({"error": "incomplete body"}));
        return;
    }

    match (method, path) {
        ("GET", "/health") | ("GET", "/") => {
            let loaded = state.lock().ok().and_then(|s| s.engine.as_ref().map(|e| e.model_name.clone()));
            write_json(
                &mut stream,
                "200 OK",
                &json!({"status": "ok", "engine": "underkeel", "version": env!("CARGO_PKG_VERSION"), "loaded_model": loaded}),
            );
        }
        ("GET", "/v1/models") => {
            let models: Vec<Value> = list_local_models()
                .into_iter()
                .map(|m| {
                    json!({
                        "id": m.name,
                        "object": "model",
                        "created": 1735689600,
                        "owned_by": "underkeel",
                        "size_bytes": m.size_bytes,
                    })
                })
                .collect();
            write_json(&mut stream, "200 OK", &json!({"object": "list", "data": models}));
        }
        ("GET", "/api/tags") => {
            let models: Vec<Value> = list_local_models()
                .into_iter()
                .map(|m| {
                    json!({
                        "name": m.name,
                        "model": m.name,
                        "size": m.size_bytes,
                        "details": {"format": "gguf", "source": m.source}
                    })
                })
                .collect();
            write_json(&mut stream, "200 OK", &json!({"models": models}));
        }
        ("POST", "/v1/chat/completions") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let model_req = req.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let do_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut messages = parse_messages(&req);
            if messages.is_empty() {
                write_json(&mut stream, "400 Bad Request", &json!({"error": "messages array is required"}));
                return;
            }
            let tool_choice_none = req.get("tool_choice").and_then(|v| v.as_str()) == Some("none");
            let tools_defs: Vec<Value> = if tool_choice_none {
                Vec::new()
            } else {
                req.get("tools")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default()
            };
            let has_tools = !tools_defs.is_empty();
            let tool_names = tool_names_from_defs(&tools_defs);
            if has_tools {
                messages = inject_tools_prompt(&messages, &tools_defs);
            }
            let mut guard = state.lock().unwrap();
            let default_ng = guard.ngram_k;
            let opts = parse_opts(&req, default_ng);
            let eng = match ensure_model(&mut guard, model_req) {
                Ok(e) => e,
                Err(msg) => {
                    write_json(&mut stream, "404 Not Found", &json!({"error": {"message": msg}}));
                    return;
                }
            };
            let created = unix_ts();
            let cid = format!("chatcmpl-uk-{created}");
            let call_prefix = format!("call_uk_{created}");
            let model_id = eng.model_name.clone();

            if do_stream {
                if write_sse_headers(&mut stream, "text/event-stream").is_err() {
                    return;
                }
                let mut hold = String::new();
                let mut raw_tool_buf = String::new();
                let mut capturing_tool = false;
                let mut prose_emitted = false;
                let mut write_ok = true;

                let rep = eng.chat_stream(&messages, &opts, |piece| {
                    if !has_tools {
                        let chunk = json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
                        });
                        write_ok = write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes()).is_ok();
                        return write_ok;
                    }
                    if capturing_tool {
                        raw_tool_buf.push_str(piece);
                        return true;
                    }
                    hold.push_str(piece);
                    if let Some(pos) = hold.find("<tool_call>") {
                        let before = hold[..pos].to_string();
                        raw_tool_buf.push_str(&hold[pos..]);
                        hold.clear();
                        capturing_tool = true;
                        if !before.is_empty() {
                            prose_emitted = true;
                            let chunk = json!({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"content": before}, "finish_reason": null}]
                            });
                            write_ok = write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes()).is_ok();
                            return write_ok;
                        }
                        return true;
                    }
                    if !prose_emitted {
                        let tr = hold.trim_start();
                        if tr.starts_with('{') || tr.starts_with("```") {
                            raw_tool_buf.push_str(&hold);
                            hold.clear();
                            capturing_tool = true;
                            return true;
                        }
                    }
                    let keep = pending_tag_prefix_len(&hold, "<tool_call>");
                    let emit_len = hold.len() - keep;
                    if emit_len > 0 {
                        let emit = hold[..emit_len].to_string();
                        hold.drain(..emit_len);
                        prose_emitted = true;
                        let chunk = json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": emit}, "finish_reason": null}]
                        });
                        write_ok = write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes()).is_ok();
                        return write_ok;
                    }
                    true
                });

                let mut final_finish = rep.finish_reason.clone();
                if has_tools && write_ok {
                    if !hold.is_empty() {
                        raw_tool_buf.push_str(&hold);
                    }
                    if !raw_tool_buf.is_empty() {
                        let (extra_prose, calls) = parse_tool_calls(&raw_tool_buf, &tool_names, &call_prefix);
                        if !extra_prose.is_empty() {
                            let chunk = json!({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"content": extra_prose}, "finish_reason": null}]
                            });
                            let _ = write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes());
                        }
                        if !calls.is_empty() {
                            for (idx, tc) in calls.iter().enumerate() {
                                let tc_chunk = json!({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": idx,
                                                "id": tc.id,
                                                "type": "function",
                                                "function": {
                                                    "name": tc.name,
                                                    "arguments": tc.arguments
                                                }
                                            }]
                                        },
                                        "finish_reason": null
                                    }]
                                });
                                let _ = write_chunk(&mut stream, format!("data: {}\n\n", tc_chunk).as_bytes());
                            }
                            final_finish = "tool_calls".to_string();
                        }
                    }
                }

                let done_chunk = json!({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
                    "usage": {
                        "prompt_tokens": rep.prompt_tokens,
                        "completion_tokens": rep.generated_tokens,
                        "total_tokens": rep.prompt_tokens + rep.generated_tokens,
                        "prefix_cache_hits": rep.prefix_hits,
                        "compacted": rep.compacted,
                        "kv_shifts": rep.kv_shifts,
                        "tokens_per_second": (rep.generated_tokens as f64) / rep.decode_s.max(1e-9),
                    }
                });
                let _ = write_chunk(&mut stream, format!("data: {}\n\ndata: [DONE]\n\n", done_chunk).as_bytes());
                end_chunks(&mut stream);
            } else {
                let rep = eng.chat_stream(&messages, &opts, |_| true);
                let tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
                let (msg_obj, final_finish) = if has_tools {
                    let (clean, calls) = parse_tool_calls(&rep.text, &tool_names, &call_prefix);
                    if !calls.is_empty() {
                        let tc_json: Vec<Value> = calls
                            .into_iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments
                                    }
                                })
                            })
                            .collect();
                        let content_val = if clean.is_empty() { Value::Null } else { Value::String(clean) };
                        (
                            json!({"role": "assistant", "content": content_val, "tool_calls": tc_json}),
                            "tool_calls".to_string(),
                        )
                    } else {
                        (json!({"role": "assistant", "content": rep.text}), rep.finish_reason.clone())
                    }
                } else {
                    (json!({"role": "assistant", "content": rep.text}), rep.finish_reason.clone())
                };
                write_json(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": final_finish
                        }],
                        "usage": {
                            "prompt_tokens": rep.prompt_tokens,
                            "completion_tokens": rep.generated_tokens,
                            "total_tokens": rep.prompt_tokens + rep.generated_tokens,
                            "prefix_cache_hits": rep.prefix_hits,
                            "compacted": rep.compacted,
                            "kv_shifts": rep.kv_shifts,
                            "prefill_ms": rep.prefill_s * 1e3,
                            "decode_ms": rep.decode_s * 1e3,
                            "tokens_per_second": tps,
                        }
                    }),
                );
            }
        }
        ("POST", "/v1/completions") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let model_req = req.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
            let do_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut guard = state.lock().unwrap();
            let default_ng = guard.ngram_k;
            let opts = parse_opts(&req, default_ng);
            let eng = match ensure_model(&mut guard, model_req) {
                Ok(e) => e,
                Err(msg) => {
                    write_json(&mut stream, "404 Not Found", &json!({"error": {"message": msg}}));
                    return;
                }
            };
            let cid = format!("cmpl-uk-{}", unix_ts());
            let created = unix_ts();
            let model_id = eng.model_name.clone();
            if do_stream {
                if write_sse_headers(&mut stream, "text/event-stream").is_err() {
                    return;
                }
                let rep = eng.generate_stream(prompt, &opts, |piece| {
                    let chunk = json!({
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "text": piece, "finish_reason": null}]
                    });
                    write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes()).is_ok()
                });
                let done = json!({
                    "id": cid, "object": "text_completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "text": "", "finish_reason": rep.finish_reason}]
                });
                let _ = write_chunk(&mut stream, format!("data: {}\n\ndata: [DONE]\n\n", done).as_bytes());
                end_chunks(&mut stream);
            } else {
                let rep = eng.generate_stream(prompt, &opts, |_| true);
                write_json(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "text": rep.text, "finish_reason": rep.finish_reason}],
                        "usage": {
                            "prompt_tokens": rep.prompt_tokens,
                            "completion_tokens": rep.generated_tokens,
                            "total_tokens": rep.prompt_tokens + rep.generated_tokens,
                            "tokens_per_second": rep.generated_tokens as f64 / rep.decode_s.max(1e-9)
                        }
                    }),
                );
            }
        }
        ("POST", "/api/chat") | ("POST", "/api/generate") => {
            // Ollama-compatible NDJSON endpoint
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let is_chat = path == "/api/chat";
            let model_req = req.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let do_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
            let mut guard = state.lock().unwrap();
            let default_ng = guard.ngram_k;
            let opts = parse_opts(&req, default_ng);
            let eng = match ensure_model(&mut guard, model_req) {
                Ok(e) => e,
                Err(msg) => {
                    write_json(&mut stream, "404 Not Found", &json!({"error": msg}));
                    return;
                }
            };
            let model_id = eng.model_name.clone();
            if do_stream {
                if write_sse_headers(&mut stream, "application/x-ndjson").is_err() {
                    return;
                }
                let rep = if is_chat {
                    let messages = parse_messages(&req);
                    eng.chat_stream(&messages, &opts, |piece| {
                        let line = format!("{}\n", json!({"model": model_id, "message": {"role": "assistant", "content": piece}, "done": false}));
                        write_chunk(&mut stream, line.as_bytes()).is_ok()
                    })
                } else {
                    let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
                    eng.generate_stream(prompt, &opts, |piece| {
                        let line = format!("{}\n", json!({"model": model_id, "response": piece, "done": false}));
                        write_chunk(&mut stream, line.as_bytes()).is_ok()
                    })
                };
                let tail = json!({
                    "model": model_id,
                    "done": true,
                    "prompt_eval_count": rep.prompt_tokens,
                    "eval_count": rep.generated_tokens,
                    "eval_duration": (rep.decode_s * 1e9) as u64,
                    "prompt_eval_duration": (rep.prefill_s * 1e9) as u64
                });
                let _ = write_chunk(&mut stream, format!("{tail}\n").as_bytes());
                end_chunks(&mut stream);
            } else {
                let rep = if is_chat {
                    eng.chat_stream(&parse_messages(&req), &opts, |_| true)
                } else {
                    eng.generate_stream(req.get("prompt").and_then(|v| v.as_str()).unwrap_or(""), &opts, |_| true)
                };
                if is_chat {
                    write_json(&mut stream, "200 OK", &json!({
                        "model": model_id,
                        "message": {"role": "assistant", "content": rep.text},
                        "done": true,
                        "eval_count": rep.generated_tokens,
                        "eval_duration": (rep.decode_s * 1e9) as u64
                    }));
                } else {
                    write_json(&mut stream, "200 OK", &json!({
                        "model": model_id,
                        "response": rep.text,
                        "done": true,
                        "eval_count": rep.generated_tokens,
                        "eval_duration": (rep.decode_s * 1e9) as u64
                    }));
                }
            }
        }
        _ => {
            write_json(&mut stream, "404 Not Found", &json!({"error": format!("unknown route {method} {path}")}));
        }
    }
}

pub fn run_server(
    host: &str,
    port: u16,
    preload_model: Option<&str>,
    max_ctx: usize,
    ngram_k: Option<usize>,
) -> std::io::Result<()> {
    let mut initial_engine = None;
    if let Some(m) = preload_model {
        if let Some(p) = resolve_local(m) {
            eprintln!("[underkeel] preloading {m} ({})...", p.display());
            initial_engine = Some(UnderkeelEngine::load(&p, m, max_ctx)?);
        } else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Model '{m}' not found locally. Run `underkeel pull {m}` first."),
            ));
        }
    }
    let state = Arc::new(Mutex::new(ServerState {
        engine: initial_engine,
        max_ctx,
        ngram_k,
    }));
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    println!("Underkeel server listening on http://{addr}");
    println!("  OpenAI API:  POST http://{addr}/v1/chat/completions");
    println!("  Ollama API:  POST http://{addr}/api/chat");
    println!("  Models:      GET  http://{addr}/v1/models");
    for stream in listener.incoming() {
        if let Ok(s) = stream {
            let st = Arc::clone(&state);
            std::thread::spawn(move || handle_client(s, st));
        }
    }
    Ok(())
}
