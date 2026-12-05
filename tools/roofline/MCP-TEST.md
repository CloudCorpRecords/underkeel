# MCP client test — underkeel-roofline

Date: 2026-12-03. Client: /tmp/test_mcp_client.py (a minimal stdio
JSON-RPC client written for this test; it sends initialize,
notifications/initialized, tools/list, one tools/call per tool, and one
deliberate error call, then compares every MCP answer against the CLI
core — roofline.api_* computed in-process).

**Route shipped: BOTH.** `roofline_mcp.py` uses the official `mcp`
Python SDK (2.3.0, installed in `.venv/`) when it is importable —
server name `underkeel-roofline`, MCPServer (the mcp 2.x rename of
FastMCP; the 1.x FastMCP import is kept as a fallback). When the SDK is
not importable (e.g. system python3), the same file falls back to a
hand-rolled stdlib JSON-RPC 2.0 implementation of initialize /
tools/list / tools/call / ping. Both routes dispatch to the identical
`call_core` -> `roofline.api_*` functions.

**Results: both routes exit 0, all five tools answer, the error call
returns a clean `isError` result (no traceback reaches the client), and
every CLI-vs-MCP agreement check passes on both routes.**

Reproduce:
```
.venv/bin/python /tmp/test_mcp_client.py "$PWD/.venv/bin/python" "$PWD/roofline_mcp.py"   # SDK route
python3          /tmp/test_mcp_client.py "$(which python3)"      "$PWD/roofline_mcp.py"   # stdlib route
```

---

## Transcript 1 — SDK route (.venv python, mcp 2.3.0)

```
>>> {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "roofline-test-client", "version": "1.0"}}}
<<< {"jsonrpc":"2.0","id":1,"result":{"capabilities":{"prompts":{"listChanged":false},"resources":{"listChanged":false,"subscribe":false},"tools":{"listChanged":false}},"protocolVersion":"2024-11-05","serverInfo":{"name":"underkeel-roofline","version":""}}}
>>> {"jsonrpc": "2.0", "method": "notifications/initialized"}
>>> {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
<<< {"jsonrpc":"2.0","id":2,"result":{"tools":[{"description":"","inputSchema":{"properties":{"model":{"title":"Model","type":"string"},"prompt_len":{"default":128,"title":"Prompt Len","type":"integer"},"chunk":{"default":128,"title":"Chunk","type":"integer"}},"required":["model"],"type":"object","title":"_bytesArguments"},"name":"roofline_bytes"},{"description":"","inputSchema":{"properties":{"model":{"title":"Model","type":"string"},"ms":{"default":null,"title":"Ms","type":"number"},"component":{"default":null,"title":"Component","type":"string"},"component_ms":{"default":null,"title":"Component Ms","type":"number"},"device":{"default":null,"title":"Device","type":"string"},"prompt_len":{"default":128,"title":"Prompt Len","type":"integer"}},"required":["model"],"type":"object","title":"_impliedArguments"},"name":"roofline_implied"},{"description":"","inputSchema":{"properties":{"model":{"title":"Model","type":"string"},"device":{"title":"Device","type":"string"},"prompt_len":{"default":128,"title":"Prompt Len","type":"integer"}},"required":["model","device"],"type":"object","title":"_predictArguments"},"name":"roofline_predict"},{"description":"","inputSchema":{"properties":{},"type":"object","title":"_formatsArguments"},"name":"roofline_formats"},{"description":"","inputSchema":{"properties":{},"type":"object","title":"_listArguments"},"name":"roofline_list"}]}}
>>> {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "roofline_list", "arguments": {}}}
<<< {"jsonrpc":"2.0","id":3,"result":{"content":[{"text":"{\n  \"models\": {\n    \"gemma-4-12b\": \"Gemma 4 12B it QAT (Q4_0 GGUF), as raced on the Steam Deck\",\n    \"llama-3.1-8b\": \"Llama 3.1 8B Instruct (Q4_K_M GGUF), dense 8B class\",\n    \"llama-3.2-3b\": \"Llama 3.2 3B Instruct (Q4_K_M GGUF), as raced on the M1 Pro vs MLX\",\n    \"qwen3-8b\": \"Qwen3 8B (Q4_K_M GGUF), dense 8B class\",\n    \"qwen3-moe-30b\": \"Qwen3-30B-A3B (Q4_K_M GGUF), as raced on the M4 Max\"\n  },\n  \"devices\": {\n    \"deck\": {\n      \"name\": \"Steam Deck (Van Gogh, LCD, 16 GB LPDDR5-5500)\",\n      \"peak_gbs\": 88,\n      \"effective_gbs\": 67\n    },\n    \"m1pro\": {\n      \"name\": \"Apple M1 Pro (Rene's MacBook Pro, 16 GB)\",\n      \"peak_gbs\": 200,\n      \"effective_gbs\": 140\n    },\n    \"m4max\": {\n      \"name\": \"Apple M4 Max (Aysha's MacBook Pro, 48 GB)\",\n      \"peak_gbs\": 546,\n      \"effective_gbs\": 390\n    }\n  },\n  \"formats\": [\n    \"F16\",\n    \"F32\",\n    \"Q4_0\",\n    \"Q4_K\",\n    \"Q5_0\",\n    \"Q5_K\",\n    \"Q6_K\",\n    \"Q8_0\"\n  ]\n}","type":"text"}],"isError":false}}
>>> {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "roofline_formats", "arguments": {}}}
<<< {"jsonrpc":"2.0","id":4,"result":{"content":[{"text":"{\n  \"F16\": {\n    \"bytes_per_block\": 2,\n    \"weights_per_block\": 1,\n    \"bytes_per_weight\": 2.0,\n    \"bits_per_weight\": 16.0\n  },\n  \"F32\": {\n    \"bytes_per_block\": 4,\n    \"weights_per_block\": 1,\n    \"bytes_per_weight\": 4.0,\n    \"bits_per_weight\": 32.0\n  },\n  \"Q4_0\": {\n    \"bytes_per_block\": 18,\n    \"weights_per_block\": 32,\n    \"bytes_per_weight\": 0.5625,\n    \"bits_per_weight\": 4.5\n  },\n  \"Q4_K\": {\n    \"bytes_per_block\": 144,\n    \"weights_per_block\": 256,\n    \"bytes_per_weight\": 0.5625,\n    \"bits_per_weight\": 4.5\n  },\n  \"Q5_0\": {\n    \"bytes_per_block\": 22,\n    \"weights_per_block\": 32,\n    \"bytes_per_weight\": 0.6875,\n    \"bits_per_weight\": 5.5\n  },\n  \"Q5_K\": {\n    \"bytes_per_block\": 176,\n    \"weights_per_block\": 256,\n    \"bytes_per_weight\": 0.6875,\n    \"bits_per_weight\": 5.5\n  },\n  \"Q6_K\": {\n    \"bytes_per_block\": 210,\n    \"weights_per_block\": 256,\n    \"bytes_per_weight\": 0.8203,\n    \"bits_per_weight\": 6.562\n  },\n  \"Q8_0\": {\n    \"bytes_per_block\": 34,\n    \"weights_per_block\": 32,\n    \"bytes_per_weight\": 1.0625,\n    \"bits_per_weight\": 8.5\n  }\n}","type":"text"}],"isError":false}}
>>> {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "roofline_bytes", "arguments": {"model": "qwen3-moe-30b"}}}
<<< {"jsonrpc":"2.0","id":5,"result":{"content":[{"text":"{\n  \"model\": \"qwen3-moe-30b\",\n  \"name\": \"Qwen3-30B-A3B (Q4_K_M GGUF), as raced on the M4 Max\",\n  \"prompt_len\": 128,\n  \"kv_format\": \"F32\",\n  \"decode_bytes_per_token\": {\n    \"attention_kv_weights\": 0.0566,\n    \"attention_o\": 0.2768,\n    \"attention_q\": 0.2265,\n    \"experts_down_q4_k\": 0.1699,\n    \"experts_down_q6_k\": 0.2477,\n    \"experts_gate_up\": 0.6795,\n    \"kv_reads\": 0.0252,\n    \"lm_head\": 0.2553,\n    \"router\": 0.0503\n  },\n  \"decode_gb_per_token\": 1.9878,\n  \"modelled_file_gb\": 18.594,\n  \"recorded_file_gb\": 18.63,\n  \"prefill_chunk\": {\n    \"chunk_tokens\": 128,\n    \"position\": 128,\n    \"parts_gb\": {\n      \"weights_once (all experts if MoE)\": 18.5937,\n      \"kv_writes\": 0.0252,\n      \"kv_reads\": 4.8318\n    },\n    \"total_gb\": 23.451,\n    \"gb_per_token\": 0.1832\n  }\n}","type":"text"}],"isError":false}}
>>> {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "roofline_implied", "arguments": {"model": "qwen3-moe-30b", "component": "experts_down_q6_k", "component_ms": 1.45, "device": "m4max"}}}
<<< {"jsonrpc":"2.0","id":6,"result":{"content":[{"text":"{\n  \"model\": \"qwen3-moe-30b\",\n  \"prompt_len\": 128,\n  \"component\": {\n    \"name\": \"experts_down_q6_k\",\n    \"ms\": 1.45,\n    \"gb\": 0.2477,\n    \"gb_per_s\": 170.8,\n    \"pct_of_spec_peak\": 31.3\n  }\n}","type":"text"}],"isError":false}}
>>> {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "roofline_predict", "arguments": {"model": "qwen3-moe-30b", "device": "m4max"}}}
<<< {"jsonrpc":"2.0","id":7,"result":{"content":[{"text":"{\n  \"model\": \"qwen3-moe-30b\",\n  \"device\": \"m4max\",\n  \"name\": \"Qwen3-30B-A3B (Q4_K_M GGUF), as raced on the M4 Max\",\n  \"on\": \"Apple M4 Max (Aysha's MacBook Pro, 48 GB)\",\n  \"prompt_len\": 128,\n  \"gb_per_token\": 1.9878,\n  \"ceiling_spec_peak_tok_s\": 274.68,\n  \"ceiling_effective_tok_s\": 196.2,\n  \"effective_gbs\": 390,\n  \"effective_label\": \"best demonstrated whole-model in-graph rate (dense 8B, Phase 3 report)\",\n  \"spec_peak_gbs\": 546,\n  \"campaign_verified_tok_s\": 119.05,\n  \"implied_gb_per_s_at_verified\": 236.6,\n  \"gap_to_effective_ceiling_tok_s\": 77.15,\n  \"pct_of_effective_ceiling\": 60.7\n}","type":"text"}],"isError":false}}
>>> {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "roofline_predict", "arguments": {"model": "nope", "device": "m4max"}}}
<<< {"jsonrpc":"2.0","id":8,"result":{"content":[{"text":"Error executing tool roofline_predict","type":"text"}],"isError":true}}

=== SUMMARY ===
serverInfo: {'name': 'underkeel-roofline', 'version': ''}
tools: ['roofline_bytes', 'roofline_implied', 'roofline_predict', 'roofline_formats', 'roofline_list']
error call isError: True | text: Error executing tool roofline_predict

=== CLI-vs-MCP AGREEMENT ===
PASS  predict == CLI core  (119.05 tok/s, ceiling 196.2)
PASS  bytes == CLI core  (1.9878 GB/token)
PASS  implied == CLI core  (170.8 GB/s)
PASS  formats == CLI core  (Q6_K {'bytes_per_block': 210, 'weights_per_block': 256, 'bytes_per_weight': 0.8203, 'bits_per_weight': 6.562})
ALL AGREE
```

---

## Transcript 2 — stdlib fallback route (system python3)

```
>>> {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "roofline-test-client", "version": "1.0"}}}
<<< {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "underkeel-roofline", "version": "1.0.0 (stdlib route)"}}}
>>> {"jsonrpc": "2.0", "method": "notifications/initialized"}
>>> {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
<<< {"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "roofline_bytes", "description": "Per-token bytes moved (decode, by component) plus one prefill chunk, for a configured model.", "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}, "prompt_len": {"type": "integer", "default": 128}, "chunk": {"type": "integer", "default": 128}}, "required": ["model"]}}, {"name": "roofline_implied", "description": "Implied GB/s from a measured time: whole-token ms and/or one component's ms.", "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}, "ms": {"type": "number"}, "component": {"type": "string"}, "component_ms": {"type": "number"}, "device": {"type": "string"}, "prompt_len": {"type": "integer", "default": 128}}, "required": ["model"]}}, {"name": "roofline_predict", "description": "Bandwidth-bound tok/s ceiling for a model on a device, with the gap to the campaign's verified number for that pair.", "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}, "device": {"type": "string"}, "prompt_len": {"type": "integer", "default": 128}}, "required": ["model", "device"]}}, {"name": "roofline_formats", "description": "The GGUF quant format table (bytes/weight, bits/weight).", "inputSchema": {"type": "object", "properties": {}}}, {"name": "roofline_list", "description": "List configured models, devices, and formats.", "inputSchema": {"type": "object", "properties": {}}}]}}
>>> {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "roofline_list", "arguments": {}}}
<<< {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "{\n \"models\": {\n  \"gemma-4-12b\": \"Gemma 4 12B it QAT (Q4_0 GGUF), as raced on the Steam Deck\",\n  \"llama-3.1-8b\": \"Llama 3.1 8B Instruct (Q4_K_M GGUF), dense 8B class\",\n  \"llama-3.2-3b\": \"Llama 3.2 3B Instruct (Q4_K_M GGUF), as raced on the M1 Pro vs MLX\",\n  \"qwen3-8b\": \"Qwen3 8B (Q4_K_M GGUF), dense 8B class\",\n  \"qwen3-moe-30b\": \"Qwen3-30B-A3B (Q4_K_M GGUF), as raced on the M4 Max\"\n },\n \"devices\": {\n  \"deck\": {\n   \"name\": \"Steam Deck (Van Gogh, LCD, 16 GB LPDDR5-5500)\",\n   \"peak_gbs\": 88,\n   \"effective_gbs\": 67\n  },\n  \"m1pro\": {\n   \"name\": \"Apple M1 Pro (Rene's MacBook Pro, 16 GB)\",\n   \"peak_gbs\": 200,\n   \"effective_gbs\": 140\n  },\n  \"m4max\": {\n   \"name\": \"Apple M4 Max (Aysha's MacBook Pro, 48 GB)\",\n   \"peak_gbs\": 546,\n   \"effective_gbs\": 390\n  }\n },\n \"formats\": [\n  \"F16\",\n  \"F32\",\n  \"Q4_0\",\n  \"Q4_K\",\n  \"Q5_0\",\n  \"Q5_K\",\n  \"Q6_K\",\n  \"Q8_0\"\n ]\n}"}], "isError": false}}
>>> {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "roofline_formats", "arguments": {}}}
<<< {"jsonrpc": "2.0", "id": 4, "result": {"content": [{"type": "text", "text": "{\n \"F16\": {\n  \"bytes_per_block\": 2,\n  \"weights_per_block\": 1,\n  \"bytes_per_weight\": 2.0,\n  \"bits_per_weight\": 16.0\n },\n \"F32\": {\n  \"bytes_per_block\": 4,\n  \"weights_per_block\": 1,\n  \"bytes_per_weight\": 4.0,\n  \"bits_per_weight\": 32.0\n },\n \"Q4_0\": {\n  \"bytes_per_block\": 18,\n  \"weights_per_block\": 32,\n  \"bytes_per_weight\": 0.5625,\n  \"bits_per_weight\": 4.5\n },\n \"Q4_K\": {\n  \"bytes_per_block\": 144,\n  \"weights_per_block\": 256,\n  \"bytes_per_weight\": 0.5625,\n  \"bits_per_weight\": 4.5\n },\n \"Q5_0\": {\n  \"bytes_per_block\": 22,\n  \"weights_per_block\": 32,\n  \"bytes_per_weight\": 0.6875,\n  \"bits_per_weight\": 5.5\n },\n \"Q5_K\": {\n  \"bytes_per_block\": 176,\n  \"weights_per_block\": 256,\n  \"bytes_per_weight\": 0.6875,\n  \"bits_per_weight\": 5.5\n },\n \"Q6_K\": {\n  \"bytes_per_block\": 210,\n  \"weights_per_block\": 256,\n  \"bytes_per_weight\": 0.8203,\n  \"bits_per_weight\": 6.562\n },\n \"Q8_0\": {\n  \"bytes_per_block\": 34,\n  \"weights_per_block\": 32,\n  \"bytes_per_weight\": 1.0625,\n  \"bits_per_weight\": 8.5\n }\n}"}], "isError": false}}
>>> {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "roofline_bytes", "arguments": {"model": "qwen3-moe-30b"}}}
<<< {"jsonrpc": "2.0", "id": 5, "result": {"content": [{"type": "text", "text": "{\n \"model\": \"qwen3-moe-30b\",\n \"name\": \"Qwen3-30B-A3B (Q4_K_M GGUF), as raced on the M4 Max\",\n \"prompt_len\": 128,\n \"kv_format\": \"F32\",\n \"decode_bytes_per_token\": {\n  \"attention_kv_weights\": 0.0566,\n  \"attention_o\": 0.2768,\n  \"attention_q\": 0.2265,\n  \"experts_down_q4_k\": 0.1699,\n  \"experts_down_q6_k\": 0.2477,\n  \"experts_gate_up\": 0.6795,\n  \"kv_reads\": 0.0252,\n  \"lm_head\": 0.2553,\n  \"router\": 0.0503\n },\n \"decode_gb_per_token\": 1.9878,\n \"modelled_file_gb\": 18.594,\n \"recorded_file_gb\": 18.63,\n \"prefill_chunk\": {\n  \"chunk_tokens\": 128,\n  \"position\": 128,\n  \"parts_gb\": {\n   \"weights_once (all experts if MoE)\": 18.5937,\n   \"kv_writes\": 0.0252,\n   \"kv_reads\": 4.8318\n  },\n  \"total_gb\": 23.451,\n  \"gb_per_token\": 0.1832\n }\n}"}], "isError": false}}
>>> {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "roofline_implied", "arguments": {"model": "qwen3-moe-30b", "component": "experts_down_q6_k", "component_ms": 1.45, "device": "m4max"}}}
<<< {"jsonrpc": "2.0", "id": 6, "result": {"content": [{"type": "text", "text": "{\n \"model\": \"qwen3-moe-30b\",\n \"prompt_len\": 128,\n \"component\": {\n  \"name\": \"experts_down_q6_k\",\n  \"ms\": 1.45,\n  \"gb\": 0.2477,\n  \"gb_per_s\": 170.8,\n  \"pct_of_spec_peak\": 31.3\n }\n}"}], "isError": false}}
>>> {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "roofline_predict", "arguments": {"model": "qwen3-moe-30b", "device": "m4max"}}}
<<< {"jsonrpc": "2.0", "id": 7, "result": {"content": [{"type": "text", "text": "{\n \"model\": \"qwen3-moe-30b\",\n \"device\": \"m4max\",\n \"name\": \"Qwen3-30B-A3B (Q4_K_M GGUF), as raced on the M4 Max\",\n \"on\": \"Apple M4 Max (Aysha's MacBook Pro, 48 GB)\",\n \"prompt_len\": 128,\n \"gb_per_token\": 1.9878,\n \"ceiling_spec_peak_tok_s\": 274.68,\n \"ceiling_effective_tok_s\": 196.2,\n \"effective_gbs\": 390,\n \"effective_label\": \"best demonstrated whole-model in-graph rate (dense 8B, Phase 3 report)\",\n \"spec_peak_gbs\": 546,\n \"campaign_verified_tok_s\": 119.05,\n \"implied_gb_per_s_at_verified\": 236.6,\n \"gap_to_effective_ceiling_tok_s\": 77.15,\n \"pct_of_effective_ceiling\": 60.7\n}"}], "isError": false}}
>>> {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "roofline_predict", "arguments": {"model": "nope", "device": "m4max"}}}
<<< {"jsonrpc": "2.0", "id": 8, "result": {"content": [{"type": "text", "text": "error: unknown model 'nope' (have: gemma-4-12b, llama-3.1-8b, llama-3.2-3b, qwen3-8b, qwen3-moe-30b)"}], "isError": true}}

=== SUMMARY ===
serverInfo: {'name': 'underkeel-roofline', 'version': '1.0.0 (stdlib route)'}
tools: ['roofline_bytes', 'roofline_implied', 'roofline_predict', 'roofline_formats', 'roofline_list']
error call isError: True | text: error: unknown model 'nope' (have: gemma-4-12b, llama-3.1-8b, llama-3.2-3b, qwen3-8b, qwen3-moe-30b)

=== CLI-vs-MCP AGREEMENT ===
PASS  predict == CLI core  (119.05 tok/s, ceiling 196.2)
PASS  bytes == CLI core  (1.9878 GB/token)
PASS  implied == CLI core  (170.8 GB/s)
PASS  formats == CLI core  (Q6_K {'bytes_per_block': 210, 'weights_per_block': 256, 'bytes_per_weight': 0.8203, 'bits_per_weight': 6.562})
ALL AGREE
```

## Re-test after calibration pass 1 (2026-12-03)

models.json changed (m4max effective_gbs 390 -> 414; see
../CALIBRATION.md Entry 2). Both routes re-run with the same client:
all four agreement checks PASS (predict == CLI core, ceiling now
208.27 at the 414 constant, flowing identically through CLI and
MCP; bytes / implied / formats PASS); the deliberate bad-model call
returns a clean isError on both routes. Agreement stays green.
