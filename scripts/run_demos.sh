#!/usr/bin/env bash
# Reproduces every committed artefact under runs/ (takes several hours on a laptop CPU; the LLM cache makes re-runs fast).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"

"$PY" -m forgeai build --brief demos/hr_policy/brief.txt   --docs demos/hr_policy/docs   --out runs/hr_policy   --unattended
"$PY" -m forgeai build --brief demos/ship_spares/brief.txt --docs demos/ship_spares/docs --out runs/ship_spares --unattended
"$PY" -m forgeai regress runs/hr_policy --docs demos/hr_policy/docs_v2 --out runs/hr_policy_regression
"$PY" -m forgeai compare runs/hr_policy baseline/hr_policy_human_agent.json --out runs/hr_policy/baseline_comparison.md
echo "ALL DEMOS DONE"
