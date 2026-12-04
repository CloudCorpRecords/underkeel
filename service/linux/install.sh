#!/bin/bash
# install.sh — install (or update) the managed Underkeel server on Linux.
#
# Installs one systemd system unit (default underkeel-server.service):
# starts at boot, Restart=on-failure (the KeepAlive analogue). Logs go to
# the journal: journalctl -u underkeel-server. One named supervisor owns
# the port; consumers probe and adopt, never bind a second instance.
#
# Idempotent: running it twice changes nothing the second time — if the
# rendered unit already matches the installed one and the service is
# enabled, the script reports "unchanged" and leaves it running.
#
# Usage:
#   service/linux/install.sh [--dry-run]
#
# Parameters (environment, with defaults):
#   UNDERKEEL_UNIT     unit name, without .service (default: underkeel-server)
#   UNDERKEEL_BIN      path to the underkeel binary
#                      (default: <repo>/target/release/underkeel if built,
#                       else `underkeel` on PATH)
#   UNDERKEEL_MODEL    model the server loads   (default: phi4:mini)
#   UNDERKEEL_PORT     port the server owns     (default: 11435)
#   UNDERKEEL_WORKDIR  server working directory (default: the repo root)
#   UNDERKEEL_USER     user the service runs as (default: $SUDO_USER or $USER)
#   UNDERKEEL_UNIT_DIR unit directory           (default: /etc/systemd/system)
#
# Root is required to write the unit + manage the service; the script
# re-execs itself through sudo when needed. --dry-run renders and diffs
# only (exit 0 = match, 3 = drift).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

UNIT="${UNDERKEEL_UNIT:-underkeel-server}"
MODEL="${UNDERKEEL_MODEL:-phi4:mini}"
PORT="${UNDERKEEL_PORT:-11435}"
WORKDIR="${UNDERKEEL_WORKDIR:-$REPO_ROOT}"
RUN_USER="${UNDERKEEL_USER:-${SUDO_USER:-$USER}}"
UNIT_DIR="${UNDERKEEL_UNIT_DIR:-/etc/systemd/system}"
UNIT_FILE="$UNIT_DIR/$UNIT.service"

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

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
sed -e "s|__BIN__|$BIN|g" \
    -e "s|__MODEL__|$MODEL|g" \
    -e "s|__PORT__|$PORT|g" \
    -e "s|__WORKDIR__|$WORKDIR|g" \
    -e "s|__USER__|$RUN_USER|g" \
    "$SCRIPT_DIR/underkeel-server.service.template" > "$TMP/$UNIT.service"

if [ -f "$UNIT_FILE" ] && cmp -s "$TMP/$UNIT.service" "$UNIT_FILE"; then
  echo "unit $UNIT.service: unchanged"
  changed=0
else
  if [ -f "$UNIT_FILE" ]; then echo "unit $UNIT.service: would update $UNIT_FILE"; else echo "unit $UNIT.service: would install $UNIT_FILE"; fi
  changed=1
  if [ "$DRY_RUN" = 1 ] && [ -f "$UNIT_FILE" ]; then
    diff -u "$UNIT_FILE" "$TMP/$UNIT.service" || true
  fi
fi

if [ "$DRY_RUN" = 1 ]; then
  if [ "$changed" = 0 ]; then echo "dry-run: installed unit matches — nothing to do."; exit 0; fi
  echo "dry-run: drift found; no changes made."; exit 3
fi

if [ "$changed" = 0 ] && systemctl is-enabled "$UNIT" >/dev/null 2>&1; then
  echo "already installed and unchanged — the running service was left untouched."
  exit 0
fi

SUDO=""
if [ "$(id -u)" != 0 ]; then SUDO="sudo"; fi
$SUDO cp "$TMP/$UNIT.service" "$UNIT_FILE"
$SUDO systemctl daemon-reload
$SUDO systemctl enable --now "$UNIT"
echo "unit $UNIT enabled and started (bin: $BIN, model: $MODEL, port: $PORT, user: $RUN_USER)"
echo "check: systemctl status $UNIT   ·   logs: journalctl -u $UNIT"
