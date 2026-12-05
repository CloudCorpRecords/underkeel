#!/bin/bash
# uninstall.sh — remove the managed Underkeel server (macOS).
#
# Boots out the LaunchAgent and removes the plist + control script.
# Logs under ~/Library/Logs/Underkeel/ are left in place (they are the
# service's history); delete that directory by hand if you want them gone.
#
#   UNDERKEEL_LABEL  agent label (default: com.underkeel.server)
#   UNDERKEEL_CTL_DIR  control script directory (default: ~/.underkeel/bin)
set -euo pipefail

LABEL="${UNDERKEEL_LABEL:-com.underkeel.server}"
CTL_DIR="${UNDERKEEL_CTL_DIR:-$HOME/.underkeel/bin}"
DOMAIN="gui/$(id -u)"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  echo "agent $LABEL unloaded"
else
  echo "agent $LABEL was not loaded"
fi
rm -f "$PLIST" "$CTL_DIR/underkeel-server"
echo "removed: $PLIST"
echo "removed: $CTL_DIR/underkeel-server"
echo "the server is down and will not start at login."
