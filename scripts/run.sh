#!/usr/bin/env bash
# Reproduce every number in the README from a clean clone. Runs one experiment at a time,
# with a cool-down between runs so a laptop stays at a sane temperature.
#   ./scripts/run.sh            # everything (~2 h on an M2 Pro, $0)
#   QUICK=1 ./scripts/run.sh    # 2,000 train pairs, ~30 min (dev + test are still full size)
set -euo pipefail
COOL="${COOL:-60}"
FT_EPOCHS="${FT_EPOCHS:-5}"
LIMIT=()
[ -n "${QUICK:-}" ] && LIMIT=(--limit-train 2000)

uv run trm data
uv run trm baselines
uv run trm run head --layers 0 --epochs 10 --batch-size 64 ${LIMIT[@]+"${LIMIT[@]}"}
for n in 6 4 2; do  # strongest first
  sleep "$COOL"
  uv run trm run "ft$n" --layers "$n" --epochs "$FT_EPOCHS" --batch-size 32 ${LIMIT[@]+"${LIMIT[@]}"}
done
uv run trm report --readme README.md
