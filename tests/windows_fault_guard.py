"""Check Windows guard visibility across launches. Never request GPU work."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def check(home, expected):
    # An independent CPU override keeps the negative control safe too.
    env = dict(os.environ, HOME=str(home), USERPROFILE=str(home), UNDERKEEL_CPU="1")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([sys.argv[1], "serve", "--port", str(port)], env=env)
    try:
        deadline = time.monotonic() + 30
        while True:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("GET", "/api/status")
                status = json.loads(conn.getresponse().read())
                assert status["engine"] == "underkeel"
                assert status["gpu_backend"] == "cpu"
                assert status["cuda_fault_guard"] is expected
                print("PASS guard =", expected)
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise
                time.sleep(0.1)
            finally:
                conn.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("Requires Windows")
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        marker = home / ".underkeel" / "cuda-fault.txt"
        check(home, False)
        marker.parent.mkdir(exist_ok=True)
        marker.write_text("CUDA error 719")
        check(home, True)
        check(home, True)
        marker.unlink()
        check(home, False)
