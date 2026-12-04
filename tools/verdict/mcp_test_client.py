#!/usr/bin/env python3
"""Real client test for the verdict MCP server.

Spawns the server under a given python, does initialize, tools/list,
one call per tool (plus the anomaly-acknowledgement variant), one
deliberate bad call, and then compares every MCP result against the
CLI core's --json output for the same inputs (the agreement checks).
Prints a transcript summary; exit 0 iff all checks pass.

Usage: mcp_test_client.py <python> <label>
"""

import json
import subprocess
import sys

HERE = __file__.rsplit("/", 1)[0]
SERVER = HERE + "/verdict_mcp.py"
CLI = HERE + "/verdict.py"

STOCK = [559.1, 559.9, 558.0, 551.6, 551.9]
NSG2 = [538.7, 541.1, 544.4, 548.0, 547.7]
BOOKENDS = [539.6, 548.9, 509.9, 549.2, 551.4]
FAKE_A = [549.2, 551.4, 548.9, 550.0, 549.8]
FAKE_B = [540.0, 509.9, 541.0, 539.0, 542.0]
SESSIONS = [119.05, 118.72, 120.49]

CALLS = [
    ("verdict_compare", {"a": STOCK, "b": NSG2, "metric": "lower"}),
    ("verdict_compare", {"a": FAKE_A, "b": FAKE_B, "metric": "lower",
                         "acknowledge_anomalies": True}),
    ("verdict_anomaly", {"series": BOOKENDS, "metric": "lower"}),
    ("verdict_formal", {"sessions": SESSIONS, "metric": "higher",
                        "bar": 122.32}),
    ("verdict_validate", {}),
]
BAD_CALL = ("verdict_compare", {"a": [1.0, 2.0], "b": [3.0, 4.0],
                                "metric": "bogus"})


def _csv(xs):
    return ",".join(str(x) for x in xs)


def cli_json(argv):
    out = subprocess.run([sys.executable, CLI, "--json"] + argv,
                         capture_output=True, text=True, cwd=HERE)
    if out.returncode != 0:
        raise RuntimeError(f"CLI failed {argv}: {out.stderr}")
    return json.loads(out.stdout)


def cli_equivalent(name, args):
    if name == "verdict_validate":
        return cli_json(["validate"])
    if name == "verdict_compare":
        argv = ["compare", "--a", _csv(args["a"]), "--b",
                _csv(args["b"]), "--metric", args.get("metric", "higher")]
        if args.get("acknowledge_anomalies"):
            argv.append("--acknowledge-anomalies")
        return cli_json(argv)
    if name == "verdict_anomaly":
        return cli_json(["anomaly", "--series", _csv(args["series"]),
                         "--metric", args.get("metric", "higher")])
    if name == "verdict_formal":
        argv = ["formal", "--sessions", _csv(args["sessions"]),
                "--metric", args.get("metric", "higher")]
        if args.get("bar") is not None:
            argv += ["--bar", str(args["bar"])]
        if args.get("vs_sessions"):
            argv += ["--vs-sessions", _csv(args["vs_sessions"])]
        return cli_json(argv)
    raise ValueError(name)


class Client:
    def __init__(self, python):
        self.p = subprocess.Popen([python, SERVER], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
        self.buf = ""
        self.next_id = 1

    def _read_msg(self):
        # Server may use NDJSON or Content-Length framing; handle both.
        while True:
            if self.buf.startswith("Content-Length:"):
                head, _, rest = self.buf.partition("\r\n\r\n")
                if not _:
                    line = self.p.stdout.readline()
                    if not line:
                        raise EOFError("server closed")
                    self.buf += line
                    continue
                n = int(head.split(":")[1].strip().split("\r\n")[0])
                while len(rest) < n:
                    chunk = self.p.stdout.read(n - len(rest))
                    if not chunk:
                        raise EOFError("server closed")
                    rest += chunk
                self.buf = rest[n:]
                return json.loads(rest[:n])
            line = self.buf or self.p.stdout.readline()
            self.buf = ""
            if not line:
                raise EOFError("server closed")
            line = line.strip()
            if not line:
                continue
            if line.startswith("Content-Length:"):
                self.buf = line + "\n"
                continue
            return json.loads(line)

    def request(self, method, params=None):
        mid = self.next_id
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": mid, "method": method}
        if params is not None:
            msg["params"] = params
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()
        while True:
            resp = self._read_msg()
            if resp.get("id") == mid:
                return resp

    def notify(self, method):
        self.p.stdin.write(json.dumps(
            {"jsonrpc": "2.0", "method": method}) + "\n")
        self.p.stdin.flush()

    def call(self, name, args):
        resp = self.request("tools/call",
                            {"name": name, "arguments": args})
        result = resp["result"]
        text = result["content"][0]["text"]
        if result.get("isError"):
            return None, text
        return json.loads(text), None

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def main():
    python, label = sys.argv[1], sys.argv[2]
    print(f"## Route: {label} (python: {python})")
    c = Client(python)
    failures = []
    try:
        init = c.request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "verdict-test-client",
                           "version": "1.0"}})
        info = init["result"]["serverInfo"]
        print(f"initialize OK: {info['name']} {info['version']}")
        c.notify("notifications/initialized")
        lst = c.request("tools/list")
        names = [t["name"] for t in lst["result"]["tools"]]
        print(f"tools/list OK: {names}")
        for want in ("verdict_compare", "verdict_anomaly",
                     "verdict_formal", "verdict_validate"):
            if want not in names:
                failures.append(f"missing tool {want}")
        for name, args in CALLS:
            got, err = c.call(name, args)
            if err is not None:
                failures.append(f"{name} {args}: tool error: {err}")
                print(f"call {name} {args}: ERROR {err}")
                continue
            want = cli_equivalent(name, args)
            agree = got == want
            print(f"call {name} {args}: OK; CLI-vs-MCP agreement: "
                  f"{'PASS' if agree else 'FAIL'}")
            if not agree:
                failures.append(f"agreement failed for {name} {args}")
        got, err = c.call(*BAD_CALL)
        clean = got is None and err and "Traceback" not in err
        print(f"bad call {BAD_CALL}: clean isError, no traceback: "
              f"{clean} ({err})")
        if not clean:
            failures.append("bad call did not produce a clean error")
    finally:
        c.close()
    print(f"route {label}: {'ALL PASS' if not failures else 'FAILURES: ' + str(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
