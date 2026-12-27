"""Loopback smoke test. Pass an Underkeel binary and optionally a local model."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import socket
import subprocess
import sys
import time


def request(path, data=None, timeout=5):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET" if data is None else "POST", path,
                     None if data is None else json.dumps(data))
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200, (response.status, body[:200])
        return json.loads(body)
    finally:
        conn.close()


def reject(headers, expected, *, at_limit=False):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        data = b"POST /api/chat HTTP/1.1\r\n" + headers
        if at_limit:
            # No end marker or EOF. The parser must stop at its own byte limit.
            sock.sendall(data.ljust(65536, b"a"))
        else:
            sock.sendall(data + b"\r\n\r\n")
            sock.shutdown(socket.SHUT_WR)
        with sock.makefile("rb") as response:
            line = response.readline()
            assert line.startswith(b"HTTP/1.1 " + expected), line


def verify_disconnect():
    """Drop one buffered chat during decode and one while it waits for the model."""
    path = "/v1/chat/completions"
    prompt = {"model": model, "stream": False, "temperature": 0, "max_tokens": 2,
              "messages": [{"role": "user", "content": "Count from 1 to 1000, writing every integer."}]}
    expected = request(path, prompt, timeout=120)["choices"]
    # An ordinary HTTP caller may half-close its request side and keep reading.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("POST", path, json.dumps(prompt))
        conn.sock.shutdown(socket.SHUT_WR)
        assert json.loads(conn.getresponse().read())["choices"] == expected
    finally:
        conn.close()
    print("PASS default HTTP half-close still receives a complete answer", flush=True)
    active = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    queued = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        active.request("POST", path, json.dumps(dict(prompt, max_tokens=128, cancel_on_disconnect=True)))
        deadline = time.monotonic() + 15
        while not request("/api/status")["busy"]:
            assert time.monotonic() < deadline, "no active decode"
            time.sleep(.05)
        queued.request("POST", path, json.dumps(dict(prompt, cancel_on_disconnect=True)))
        queued.close()
        time.sleep(.3)
    finally:
        active.close()
        queued.close()
    deadline = time.monotonic() + 45
    while True:
        logs = request("/api/logs")["logs"]
        stops = sorted(row["tokens"] for row in logs if row["status"] == 499 and row["path"] == path)
        if len(stops) == 2:
            break
        assert time.monotonic() < deadline, ("missing cancellations", stops)
        time.sleep(.1)
    assert stops[0] == 0 and 0 < stops[1] < 128, stops
    assert request(path, dict(prompt, cancel_on_disconnect=True), timeout=120)["choices"] == expected
    assert not request("/api/status")["busy"]
    print("PASS queued and active disconnects, next identical request completed, engine idle", stops, flush=True)


def verify():
    deadline = time.monotonic() + 60
    while True:
        try:
            status = request("/api/status")
            break
        except OSError:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise
            time.sleep(0.1)
    assert status["engine"] == "underkeel"
    reject(b"Content-Length: 16777217", b"413")
    reject(b"Content-Length: NaN", b"400")
    reject(b"Content-Length: 4\r\nContent-Length: 4", b"400")
    reject(b"Content-Length: 32", b"400")
    reject(b"Transfer-Encoding: chunked", b"400")
    reject(b"X-Test: ", b"400", at_limit=True)
    assert request("/api/status")["engine"] == "underkeel"
    print("PASS framing, request limits and post-error health", flush=True)
    if not model:
        return

    prompt = {"model": model, "stream": False, "temperature": 0, "max_tokens": 4,
              "messages": [{"role": "user", "content": "Answer with the single word YES."}]}
    first = request("/v1/chat/completions", prompt, timeout=120)
    repeat = request("/v1/chat/completions", prompt, timeout=120)
    assert first["choices"] == repeat["choices"]
    usage = repeat["usage"]
    status = request("/api/status")
    assert usage["prefix_cache_hits"] == usage["prompt_tokens"] - 1 > 0, usage
    assert status["prefix_hits"] == usage["prefix_cache_hits"], (status["prefix_hits"], usage["prefix_cache_hits"])
    print("PASS status matches repeated-prompt cache usage", flush=True)

    if "--disconnect" in sys.argv:
        verify_disconnect()

    def complete(i):
        result = request("/v1/chat/completions", {
            "model": model, "stream": False, "temperature": 0, "max_tokens": 48,
            "messages": [{"role": "user", "content": f"Count from {i} to 100."}]
        }, timeout=120)
        assert result["choices"][0]["message"]["content"].strip()

    busy = False
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(complete, i) for i in range(1, 5)]
        while not all(job.done() for job in jobs):
            status = request("/api/status", timeout=3)
            assert status["engine"] == "underkeel"
            busy |= status["busy"]
            time.sleep(0.05)
        for job in jobs:
            job.result()
    assert busy and not request("/api/status")["busy"]
    print("PASS four concurrent requests, live status and return to idle")


if __name__ == "__main__":
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    model = sys.argv[2] if len(sys.argv) > 2 else None
    cmd = [sys.argv[1], "serve", "--port", str(port)]
    if model:
        cmd.extend(["--model", model])
    proc = subprocess.Popen(cmd)
    try:
        verify()
    finally:
        proc.terminate()
        proc.wait(timeout=10)
