#!/usr/bin/env bash
# Turn the background jobs on (default) or off:  ./install_schedule.sh [off]
#   com.nbaprops.auto  runs the model every 30 minutes
#   com.nbaprops.app   keeps the dashboard running at http://localhost:8501 (restarts it if it stops)
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
AGENTS="$HOME/Library/LaunchAgents"

for LABEL in com.nbaprops.auto com.nbaprops.app; do
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
done
if [ "${1:-on}" = "off" ]; then
  rm -f "$AGENTS/com.nbaprops.auto.plist" "$AGENTS/com.nbaprops.app.plist"
  echo "Background jobs turned off."; exit 0
fi

mkdir -p "$AGENTS" "$DIR/data"
cat > "$AGENTS/com.nbaprops.auto.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.nbaprops.auto</string>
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
cat > "$AGENTS/com.nbaprops.app.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.nbaprops.app</string>
  <key>ProgramArguments</key><array>
    <string>$DIR/.venv/bin/python</string><string>$DIR/.venv/bin/streamlit</string><string>run</string>
    <string>$DIR/app.py</string><string>--server.port</string><string>8501</string>
    <string>--server.headless</string><string>true</string><string>--browser.gatherUsageStats</string><string>false</string>
  </array>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>$DIR/data/app.out</string>
  <key>StandardErrorPath</key><string>$DIR/data/app.err</string>
</dict></plist>
PL
launchctl bootstrap "gui/$(id -u)" "$AGENTS/com.nbaprops.auto.plist"
launchctl bootstrap "gui/$(id -u)" "$AGENTS/com.nbaprops.app.plist"
echo "Background jobs on: model every 30 minutes, dashboard always at http://localhost:8501"
