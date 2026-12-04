# Running the Underkeel server as a managed service

A server started in a terminal dies with the terminal. These installers
give the server a **supervisor**: one named entry per machine that starts
it at login/boot and restarts it when it crashes. The pattern is the one
verified live on our own machines (macOS: `kill -9` → auto-restart
answering again in 17 s), packaged so a user can install it instead of
hand-placing files.

The invariant on every OS: **one named supervisor entry owns the serve
port; logs live in one known place; controls only ever talk to the
supervisor, never run the binary directly.** Consumers (Xod, another app)
probe the port and *adopt* a running server — they never bind a second
instance.

## macOS — LaunchAgent

```bash
cargo build --release            # from the repo root, once
service/macos/install.sh         # defaults: label com.underkeel.server,
                                 # model phi4:mini, port 11435
~/.underkeel/bin/underkeel-server status
```

Installs `~/Library/LaunchAgents/com.underkeel.server.plist`
(`RunAtLoad` + `KeepAlive`, `ThrottleInterval` 10) and the control script
`~/.underkeel/bin/underkeel-server` (`start | stop | restart | status |
logs [n] | pid`). Logs: `~/Library/Logs/Underkeel/server.log` (+
`-error.log`). Uninstall: `service/macos/uninstall.sh`.

The installer is **idempotent** — run it again and it reports "unchanged"
and leaves the running service alone. `service/macos/install.sh
--dry-run` renders the configuration and diffs it against what is
installed without changing anything.

Parameters (environment): `UNDERKEEL_BIN`, `UNDERKEEL_MODEL`,
`UNDERKEEL_PORT`, `UNDERKEEL_WORKDIR`, `UNDERKEEL_LABEL`,
`UNDERKEEL_LOG_DIR`, `UNDERKEEL_CTL_DIR`.

## Windows — scheduled task

From this repo on the Windows machine, in PowerShell:

```powershell
cargo build --release
.\service\windows\install.ps1    # defaults: task TreeUnderkeelServer,
                                 # model phi4:mini, port 11435
%USERPROFILE%\.underkeel\bin\underkeel-server.cmd status
```

Registers one Task Scheduler task, `TreeUnderkeelServer`, in the
**interactive logon session** (a process started over SSH is reaped when
the session ends, so the desktop session must own it), running a wrapper
that redirects output to `%USERPROFILE%\.underkeel\logs\server.log`,
with restart-on-failure (1 minute, 3 attempts) as the KeepAlive
analogue. Keep the house discipline for task actions on shared machines:
hidden, no visible console windows. Uninstall:
`.\service\windows\uninstall.ps1`.

## Linux — systemd unit

```bash
cargo build --release
service/linux/install.sh         # defaults: unit underkeel-server,
                                 # model phi4:mini, port 11435
systemctl status underkeel-server
journalctl -u underkeel-server
```

Installs one system unit (`Restart=on-failure`, `RestartSec=10`,
`WantedBy=multi-user.target`) — a system unit rather than a user unit,
because a user bus is not guaranteed to exist (headless machines, games
consoles). Controls are `systemctl start|stop|restart|status
underkeel-server`; logs are the journal. Uninstall:
`service/linux/uninstall.sh`.

## Which parameters matter

- **Port (default 11435)** — whoever owns it, everything else points at
  it. Xod's Underkeel provider defaults to `http://127.0.0.1:11435/v1`.
- **Model (default phi4:mini)** — the model loaded at service start. A
  chat request naming a different model makes the server load/switch to
  it on demand; the service parameter is only the cold-start resident.
- **Binary path** — the installer prefers the repo's own
  `target/release/underkeel` build, so re-running the installer after a
  rebuild + `install.sh` is also the upgrade path (it detects the changed
  plist only if a parameter changed; to force a reload after rebuilding
  the same path, use the control script's `restart`).
