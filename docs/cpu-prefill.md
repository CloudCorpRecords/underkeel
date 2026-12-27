# CPU prompt processing

The dense GGUF CPU backend batches up to 16 uncached prompt tokens. Each matrix row is dequantized once per block. Attention consumes each position in causal order. The final prefix layer only needs the key and value cache for later generation. Decode and sampling continue to use the single-token path.

Set UNDERKEEL_CPU_SERIAL_PREFILL=1 before starting the engine to restore the original serial prefix path. Leave the variable unset for normal batching. This is independent of the CUDA startup guard. The disable-cuda build excludes the CUDA backend.

## Reproduce on Windows

Use a stock local GGUF supported by the dense CPU backend. The fixture compares every cached key and value and the next vocabulary logits by bit pattern after full ingestion and prefix rewinds. It needs no network.

~~~powershell
$env:UNDERKEEL_CPU = '1'
$env:UNDERKEEL_TEST_GGUF = 'C:\models\Llama-3.2-1B-Instruct-Q4_K_M.gguf'
cargo test --release --features disable-cuda --lib
cargo test --release --features disable-cuda --lib block_matches_serial_and_rewind -- --ignored
~~~

Tested locally on Llama 3.2 1B and 3B Instruct Q4_K_M and Qwen3 0.6B Q8_0. This does not validate other architectures, GPU execution, or changes to numeric precision.
