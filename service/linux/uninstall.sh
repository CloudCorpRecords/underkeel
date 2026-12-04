#!/bin/bash
# uninstall.sh — remove the managed Underkeel server (Linux).
# Disables and stops the systemd unit and removes the unit file.
# Journal history is kept by journald.
#
#   UNDERKEEL_UNIT      unit name, without .service (default: underkeel-server)
#   UNDERKEEL_UNIT_DIR  unit directory (default: /etc/systemd/system)
set -euo pipefail

UNIT="${UNDERKEEL_UNIT:-underkeel-server}"
UNIT_DIR="${UNDERKEEL_UNIT_DIR:-/etc/systemd/system}"
SUDO=""
if [ "$(id -u)" != 0 ]; then SUDO="sudo"; fi

$SUDO systemctl disable --now "$UNIT" 2>/dev/null || true
$SUDO rm -f "$UNIT_DIR/$UNIT.service"
$SUDO systemctl daemon-reload
echo "unit $UNIT removed; the server is down and will not start at boot."
