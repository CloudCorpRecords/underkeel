# Underkeel server reliability checks

## Windows CPU fallback

On Windows, a reported CUDA error 700 or 719 at stream synchronization, kernel launch or graph launch creates a per-user file at `~/.underkeel/cuda-fault.txt`. The first error is preserved. At the next start a guarded build checks the file before opening the driver and routes supported dense models to CPU. The status endpoint reports `cuda_fault_guard`. This field reflects the guard at startup, not whether the current request failed. The failed process can still exit and the caller can lose that request. An abrupt system reset or an unwritable home directory can prevent the file from being saved.

If a system has already crashed, keep the CPU build selected. To manually prevent a future guard-aware Windows build from trying CUDA, create the file before launch. A short incident note is sufficient. Older builds ignore it. Only after resolving the GPU issue, stop the server, archive the file outside the marker path and restart a CUDA-enabled build. The CPU-only binary always stays on CPU.

Run `python tests/windows_fault_guard.py target/guard/release/underkeel.exe` against a standard Windows build to check marker state over four fresh processes. This uses an isolated temporary home and an independent CPU override. It does not inject a real device failure.

For a machine with unstable CUDA, build a separate executable. This feature disables NVIDIA driver loading even for status probes. The dense CPU backend has narrower model support and can take much longer for large prompts. Use the CPU executable for both tests below. No global driver or environment changes are required.

```powershell
cargo build --release --locked --features disable-cuda --bin underkeel --target-dir target/cpu
cargo test --release --locked --features disable-cuda --target-dir target/cpu -- --test-threads=1
python tests/soak_server.py target/cpu/release/underkeel.exe --backend cpu
```

The soak test requires a local llama3.2:3b. It starts one private child, changes the expected number on every request and checks the response and health without retries. Use --long for repeated prompt processing. The backend argument verifies the actual execution path after loading. It does not select the device. GPU kernel tests are excluded from the disable-cuda build.

## Buffered chat cancellation

Run `python tests/server_reliability.py path/to/underkeel.exe llama3.2:1b --disconnect` with a local model on CPU. The test exercises the queue, early decode termination, a following request and HTTP half-close compatibility.

For non-streaming `POST /v1/chat/completions`, clients that keep their request socket open until the response may set `"cancel_on_disconnect": true`. The server treats EOF as cancellation before generation and at text callbacks during decode. It records status 499 in the local request log. A model load or prompt prefill already underway may finish first. Leave this option off for clients or intermediaries that half-close the connection while awaiting a reply.

## Standard build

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
