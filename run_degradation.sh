#!/usr/bin/env bash
set -euo pipefail

CONFIG="configs/algorithms/sac.json"  # Update to your actual path
COEFFICIENTS=(0.005 0.01 0.015 0.02)

# Back up the original configuration
BACKUP=$(mktemp)
cp "$CONFIG" "$BACKUP"

# Restore the original configuration when the script exits
trap 'cp "$BACKUP" "$CONFIG"; rm -f "$BACKUP"' EXIT

for coefficient in "${COEFFICIENTS[@]}"; do
    echo "=========================================="
    echo "Training SAC: degradation = $coefficient"
    echo "=========================================="

    # Modify only the degradation coefficient in the JSON
    python - "$CONFIG" "$coefficient" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
coefficient = float(sys.argv[2])

with path.open() as f:
    config = json.load(f)

config["sac"]["degradation_cost_per_kwh"] = coefficient

with path.open("w") as f:
    json.dump(config, f, indent=2)
    f.write("\n")
PY

    python -m harness sac

    echo "Finished degradation = $coefficient"
done

echo "All experiments completed."
