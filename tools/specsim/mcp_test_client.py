#!/usr/bin/env python3
"""Real client test for the specsim MCP server.

Spawns the server under a given python, does initialize, tools/list,
one call per tool (plus an alpha-offset variant of predict), one
deliberate bad call, and then compares every MCP result against the
CLI core's --json output for the same inputs (the agreement checks).
Prints a transcript summary; exit 0 iff all checks pass.

Usage: mcp_test_client.py <python> <label>
"""

import json
import subprocess
import sys

HERE = __file__.rsplit("/", 1)[0]
SERVER = HERE + "/specsim_mcp.py"
CLI = HERE + "/specsim.py"

CALLS = [
    ("specsim_predict", {"profile": "moe-qwen3-0.6b",
                         "verify": {"fixed_ms": 3.2, "marginal_ms": 5.9},
                         "ks": [2, 4]}),
    ("specsim_predict", {"profile": "moe-qwen3-0.6b",
                         "verify": {"table_ms": {"2": 29.4, "4": 36.6,
                                                 "8": 50.5}},
                         "ks": [2], "alpha_offset": 0.1}),
    ("specsim_breakeven", {"profile": "llama8b-llama3b", "ks": [2, 8]}),
    ("specsim_profiles", {}),
    ("specsim_validate", {}),
]
BAD_CALL = ("specsim_predict", {"profile": "no-such-profile",
                                "verify": {"fixed_ms": 1.0,
                                           "marginal_ms": 1.0},
                                "ks": [2]})


def _ks(xs):
    return ",".join(str(x) for x in xs)


def cli_json(argv):
    out = subprocess.run([sys.executable, CLI, "--json"] + argv,
                         capture_output=True, text=True, cwd=HERE)
    if out.returncode != 0:
        raise RuntimeError(f"CLI failed {argv}: {out.stderr}")
    return json.loads(out.stdout)


def cli_equivalent(name, args):
    if name == "specsim_validate":
        return cli_json(["validate"])
    if name == "specsim_profiles":
        return cli_json(["profiles"])
    if name == "specsim_predict":
        argv = ["predict", "--profile", args["profile"]]
        v = args["verify"]
        if "table_ms" in v:
            argv += ["--verify-table", ",".join(
                f"{k}:{v['table_ms'][k]}" for k in
                sorted(v["table_ms"], key=int))]
        else:
            argv += ["--verify-fixed", str(v.get("fixed_ms", 0.0)),
                     "--verify-marginal", str(v.get("marginal_ms", 0.0))]
        if args.get("ks"):
            argv += ["--k", _ks(args["ks"])]
        if args.get("alpha_offset"):
            argv += ["--alpha-offset", str(args["alpha_offset"])]
        return cli_json(argv)
    if name == "specsim_breakeven":
        argv = ["breakeven", "--profile", args["profile"]]
        if args.get("ks"):
            argv += ["--k", _ks(args["ks"])]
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
            "clientInfo": {"name": "specsim-test-client",
                           "version": "1.0"}})
        info = init["result"]["serverInfo"]
        print(f"initialize OK: {info['name']} {info['version']}")
        c.notify("notifications/initialized")
        lst = c.request("tools/list")
        names = [t["name"] for t in lst["result"]["tools"]]
        print(f"tools/list OK: {names}")
        for want in ("specsim_predict", "specsim_breakeven",
                     "specsim_profiles", "specsim_validate"):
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
