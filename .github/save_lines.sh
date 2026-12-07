#!/usr/bin/env bash
# Encrypt today's and yesterday's line files and force-push them to the lines-data branch
# (odds can't be published, see src/lines_vault.py). Called every 5 minutes during a run and at the end.
set -euo pipefail
python src/lines_vault.py pack >/dev/null
[ -d vault ] || exit 0
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
export GIT_INDEX_FILE="$RUNNER_TEMP/lines-index"
git add -f vault
commit=$(git commit-tree "$(git write-tree)" -m "Line logger $(date -u +%F' '%H:%M)")
git push -f -q origin "$commit:refs/heads/lines-data"
