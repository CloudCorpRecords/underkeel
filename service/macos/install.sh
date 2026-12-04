#!/bin/bash
# install.sh — install (or update) the managed Underkeel server on macOS.
#
# Places one named LaunchAgent (__LABEL__, default com.underkeel.server) and
# the underkeel-server control script. The agent starts the server at login
# and launchd restarts it on any exit. This is the packaged form of the
# pattern verified live in production (see ../../README.md, "managed
# service"); one named supervisor owns the port — consumers probe and
# adopt, never bind a second instance.
#
# Idempotent: running it twice changes nothing the second time. If the
# rendered plist and control script already match what is installed, the
# script reports "unchanged" and leaves the running service untouched.
#
# Usage:
#   service/macos/install.sh [--dry-run]
#
# Parameters (environment, with defaults):
#   UNDERKEEL_LABEL    LaunchAgent label        (default: com.underkeel.server)
#   UNDERKEEL_BIN      path to the underkeel binary
#                      (default: <repo>/target/release/underkeel if built,
#                       else `underkeel` on PATH)
#   UNDERKEEL_MODEL    model the server loads   (default: phi4:mini)
#   UNDERKEEL_PORT     port the server owns     (default: 11435)
#   UNDERKEEL_WORKDIR  server working directory (default: the repo root)
#   UNDERKEEL_LOG_DIR  log directory            (default: ~/Library/Logs/Underkeel)
#   UNDERKEEL_CTL_DIR  control script directory (default: ~/.underkeel/bin)
#
# --dry-run renders everything and diffs it against what is installed,
# changing nothing. Exit code 0 means "installed state matches" in
# --dry-run mode; 3 means drift was found.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

LABEL="${UNDERKEEL_LABEL:-com.underkeel.server}"
MODEL="${UNDERKEEL_MODEL:-phi4:mini}"
PORT="${UNDERKEEL_PORT:-11435}"
WORKDIR="${UNDERKEEL_WORKDIR:-$REPO_ROOT}"
LOG_DIR="${UNDERKEEL_LOG_DIR:-$HOME/Library/Logs/Underkeel}"
CTL_DIR="${UNDERKEEL_CTL_DIR:-$HOME/.underkeel/bin}"
LOG="$LOG_DIR/server.log"
ERR="$LOG_DIR/server-error.log"

if [ -n "${UNDERKEEL_BIN:-}" ]; then
  BIN="$UNDERKEEL_BIN"
elif [ -x "$REPO_ROOT/target/release/underkeel" ]; then
  BIN="$REPO_ROOT/target/release/underkeel"
elif command -v underkeel >/dev/null 2>&1; then
  BIN="$(command -v underkeel)"
else
  echo "error: no underkeel binary found." >&2
  echo "  build it first:  (cd \"$REPO_ROOT\" && cargo build --release)" >&2
  echo "  or point at one: UNDERKEEL_BIN=/path/to/underkeel $0" >&2
  exit 1
fi
[ -x "$BIN" ] || { echo "error: binary not executable: $BIN" >&2; exit 1; }

DOMAIN="gui/$(id -u)"
PLIST_DST="$HOME/Library/LaunchAgents/$LABEL.plist"
CTL_DST="$CTL_DIR/underkeel-server"
DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

render() { # render <template> <out>
  sed -e "s|__LABEL__|$LABEL|g" \
      -e "s|__BIN__|$BIN|g" \
      -e "s|__MODEL__|$MODEL|g" \
      -e "s|__PORT__|$PORT|g" \
      -e "s|__WORKDIR__|$WORKDIR|g" \
      -e "s|__LOG__|$LOG|g" \
      -e "s|__ERR__|$ERR|g" \
      "$1" > "$2"
}
render "$SCRIPT_DIR/com.underkeel.server.plist.template" "$TMP/agent.plist"
render "$SCRIPT_DIR/underkeel-server.template" "$TMP/underkeel-server"

# XML sanity of the rendered plist (python3 plistlib — present on every macOS).
python3 -c 'import plistlib,sys; plistlib.load(open(sys.argv[1],"rb"))' "$TMP/agent.plist" \
  || { echo "error: rendered plist failed to parse" >&2; exit 1; }

changed=0
check_one() { # check_one <rendered> <installed> <what>
  if [ -f "$2" ] && cmp -s "$1" "$2"; then
    echo "$3: unchanged"
  else
    if [ -f "$2" ]; then echo "$3: would update $2"; else echo "$3: would install $2"; fi
    changed=1
    if [ "$DRY_RUN" = 1 ] && [ -f "$2" ]; then
      diff -u "$2" "$1" || true
    fi
  fi
}
check_one "$TMP/agent.plist" "$PLIST_DST" "LaunchAgent $LABEL"
check_one "$TMP/underkeel-server" "$CTL_DST" "control script $CTL_DST"

if [ "$DRY_RUN" = 1 ]; then
  if [ "$changed" = 0 ]; then
    echo "dry-run: installed state matches the rendered configuration — nothing to do."
    exit 0
  fi
  echo "dry-run: drift found (see above); no changes made."
  exit 3
fi

if [ "$changed" = 0 ]; then
  echo "already installed and unchanged — the running service was left untouched."
  exit 0
fi

mkdir -p "$HOME/Library/LaunchAgents" "$LOG_DIR" "$CTL_DIR"
cp "$TMP/agent.plist" "$PLIST_DST"
cp "$TMP/underkeel-server" "$CTL_DST"
chmod +x "$CTL_DST"

# (Re)load the agent so the new files take effect. If it was loaded with an
# older plist, bootout first — ProgramArguments only re-read at bootstrap.
if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
fi
launchctl bootstrap "$DOMAIN" "$PLIST_DST"
echo "agent $LABEL loaded (bin: $BIN, model: $MODEL, port: $PORT)"

# Best-effort wait for the server to answer (first model load takes a while).
for i in $(seq 1 30); do
  if curl -s --max-time 3 "http://127.0.0.1:$PORT/api/status" >/dev/null 2>&1; then
    echo "server answering on port $PORT:"
    "$CTL_DST" status || true
    exit 0
  fi
  sleep 2
done
echo "note: agent loaded but the server is not answering yet on port $PORT — check: $CTL_DST logs"
