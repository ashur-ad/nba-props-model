#!/usr/bin/env bash
# Turn the automatic runs on (default) or off:  ./install_schedule.sh [off]
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
LABEL=com.nbaprops.auto
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
if [ "${1:-on}" = "off" ]; then
  rm -f "$PLIST"; echo "Automatic runs turned off."; exit 0
fi

mkdir -p "$HOME/Library/LaunchAgents" "$DIR/data"
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array>
    <string>$DIR/.venv/bin/python</string><string>$DIR/src/auto.py</string>
  </array>
  <key>WorkingDirectory</key><string>$DIR/src</string>
  <key>StartInterval</key><integer>1800</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$DIR/data/launchd.out</string>
  <key>StandardErrorPath</key><string>$DIR/data/launchd.err</string>
</dict></plist>
PL
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Automatic runs turned on: every 30 minutes while the Mac is awake."
