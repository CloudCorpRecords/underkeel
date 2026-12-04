# Underkeel TTS spike (qwen3-tts)

Voice Studio treats Underkeel as the Apple Silicon accelerant for Qwen3-TTS.

## Current status

- Text LLM path: production (`qwen3`, etc.)
- `GET /v1/audio/status`: discovers local `qwen3-tts` Talker GGUFs + streaming contract
- `/v1/audio/speech`: **stub** — returns `501` with machine-readable next steps until Talker load lands
- `/v1/audio/speech` with `{"stream":true}`: SSE stub events (`status` → `error` → `done`)
- Detection helper: `underkeel::tts` inspects GGUF `general.architecture == qwen3-tts`

## Next implementation slices

1. Import Talker + tokenizer GGUFs from qwentts.cpp conversion
2. Map Talker blocks onto existing `GgufLlm` Qwen3 Metal kernels + codec head (vocab 3072)
3. Code Predictor MTP (15 acoustic books)
4. Code2Wav Metal (or hybrid decode in Voice Studio)

## Probe from Voice Studio

```bash
curl -s http://127.0.0.1:11434/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"model":"qwen3-tts","voice":"demo","input":"hello"}'
```