#!/usr/bin/env bash
# Double-click to open the dashboard. It runs in the background (see install_schedule.sh),
# so you can close this window and the browser tab whenever you like.
cd "$(dirname "$0")"
if ! curl -s -o /dev/null http://localhost:8501; then
  launchctl list | grep -q com.nbaprops.app || ./install_schedule.sh
  for i in $(seq 1 20); do curl -s -o /dev/null http://localhost:8501 && break; sleep 1; done
fi
open http://localhost:8501
