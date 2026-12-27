"""Exercise repeated prefill and decode against a single local server, without retries."""
import argparse
import http.client
import json
import socket
import subprocess
import time


def request(path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        conn.request("GET" if body is None else "POST", path,
                     None if body is None else json.dumps(body))
        r = conn.getresponse()
        raw = r.read()
        assert r.status == 200, (r.status, raw[:100])
        return json.loads(raw)
    finally:
        conn.close()


def run():
    deadline = time.monotonic() + 120
    while True:
        try:
            status = request("/api/status")
            break
        except OSError:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise
            time.sleep(0.15)
    assert status["engine"] == "underkeel" and status["execution_path"] == args.backend, status
    print("PID", proc.pid, status["gpu_name"], flush=True)
    for i in range(args.requests):
        nonce = str(100000 + i * 73)
        prompt = ""
        if args.long:
            prompt = f"Record {nonce}.\n" + ("The warehouse is open Monday through Friday.\n" * (36 + i % 5))
        prompt += f"Reply with just this exact number: {nonce}"
        result = request("/v1/chat/completions", dict(
            model=model, temperature=0, stream=False, max_tokens=16,
            messages=[dict(role="user", content=prompt)]))
        answer = result["choices"][0]["message"]["content"]
        assert nonce in answer, (nonce, answer)
        assert proc.poll() is None and request("/api/status")["engine"] == "underkeel"
        print("PASS", i + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--backend", required=True, choices=["cpu", "keel"])
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    model = "llama3.2:3b"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([args.binary, "serve", "--port", str(port), "--model", model])
    try:
        run()
    finally:
        proc.terminate()
        proc.wait(timeout=15)
