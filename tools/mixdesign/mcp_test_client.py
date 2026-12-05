#!/usr/bin/env python3
"""Real client test for the mixdesign MCP server.

Spawns the server under a given python, does initialize, tools/list,
one call per tool, one deliberate bad call, and then compares every
MCP result against the CLI core's --json output for the same inputs
(the agreement checks). Prints a transcript summary; exit 0 iff all
checks pass.

Usage: mcp_test_client.py <python> <label>
"""

import json
import subprocess
import sys

HERE = __file__.rsplit("/", 1)[0]
SERVER = HERE + "/mixdesign_mcp.py"
CLI = HERE + "/mixdesign.py"

CALLS = [
    ("mixdesign_list", {}),
    ("mixdesign_census", {"model": "llama-3.2-3b"}),
    ("mixdesign_design", {"model": "llama-3.2-3b", "device": "m1pro",
                          "cut_pct": 10.0}),
    ("mixdesign_design", {"model": "gemma-4-12b", "device": "deck",
                          "target_gb": 6.46}),
    ("mixdesign_validate", {}),
]
BAD_CALL = ("mixdesign_design", {"model": "no-such-model",
                                 "cut_pct": 10.0})


def cli_json(argv):
    out = subprocess.run([sys.executable, CLI, "--json"] + argv,
                         capture_output=True, text=True, cwd=HERE)
    if out.returncode != 0:
        raise RuntimeError(f"CLI failed {argv}: {out.stderr}")
    return json.loads(out.stdout)


def cli_equivalent(name, args):
    if name == "mixdesign_list":
        return cli_json(["list"])
    if name == "mixdesign_validate":
        return cli_json(["validate"])
    if name == "mixdesign_census":
        return cli_json(["census", "--model", args["model"]])
    if name == "mixdesign_design":
        argv = ["design", "--model", args["model"]]
        if args.get("device"):
            argv += ["--device", args["device"]]
        if args.get("cut_pct") is not None:
            argv += ["--cut-pct", str(args["cut_pct"])]
        if args.get("target_gb") is not None:
            argv += ["--target-gb", str(args["target_gb"])]
        if args.get("target_toks") is not None:
            argv += ["--target-toks", str(args["target_toks"])]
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
            "clientInfo": {"name": "mixdesign-test-client",
                           "version": "1.0"}})
        info = init["result"]["serverInfo"]
        print(f"initialize OK: {info['name']} {info['version']}")
        c.notify("notifications/initialized")
        lst = c.request("tools/list")
        names = [t["name"] for t in lst["result"]["tools"]]
        print(f"tools/list OK: {names}")
        for want in ("mixdesign_census", "mixdesign_design",
                     "mixdesign_validate", "mixdesign_list"):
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
