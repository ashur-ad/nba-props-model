#!/usr/bin/env bash
# Double-click to open the dashboard in your browser. Close this window to stop it.
cd "$(dirname "$0")"
exec .venv/bin/streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
