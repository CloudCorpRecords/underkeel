# Underkeel server reliability checks

Run from a Windows checkout with the NVIDIA driver installed. Use a local stock GGUF visible to `underkeel list`. No downloads or credentials are required by the smoke test.

```powershell
cargo build --release --locked --bin underkeel
cargo test --release --locked -- --test-threads=1
python tests/server_reliability.py target/release/underkeel.exe
python tests/server_reliability.py target/release/underkeel.exe llama3.2:3b
```

The test starts a private loopback server on an ephemeral port and stops only its own child. The model-free checks exercise request framing, size limits and recovery after a bad request. The model test sends four concurrent OpenAI chat requests and probes /api/status during generation. It checks for nonempty completions and return to idle.

On Windows the server thread owns model operations, including preload, generation, KV reset and unload. A FIFO queue holds up to 16 waiting requests. Overflow returns HTTP 503. Status and model discovery stay separate. One active generation per resident engine remains the limit. Clients should back off after 503 and avoid replaying partial tool streams. Send a fixed Content-Length. Headers including the request line are limited to 64 KiB and bodies to 16 MiB. Socket read and write timeouts apply to individual I/O operations.

For XOD, point the test profile at this binary with XOD_UNDERKEEL_PATH and at a private loopback port with XOD_UNDERKEEL_URL. A saved underkeel_path takes precedence. Probe /api/status for engine=underkeel before launching anything on an existing port. Record server restarts separately from correct answers. A recovered request still counts as a server failure. A failed CUDA stream may require process replacement by the owning client or service supervisor.
