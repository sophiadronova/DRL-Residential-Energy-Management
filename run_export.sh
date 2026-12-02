#!/usr/bin/env bash
set -euo pipefail

# Compare SAC with and without grid export (solar only).

CONFIG="configs/shared.json"

# Save the original configuration.
BACKUP=$(mktemp)
cp "$CONFIG" "$BACKUP"

# Restore the original configuration on exit.
trap 'cp "$BACKUP" "$CONFIG"; rm -f "$BACKUP"' EXIT

run_experiment() {
    local name="$1"
    local export="$2"

    echo ""
    echo "=========================================="
    echo "Running SAC: $name"
    echo "Grid export: $export"
    echo "=========================================="

    python - "$CONFIG" "$export" <<'PY'
import json
import sys

path, export = sys.argv[1:]

with open(path) as f:
    data = json.load(f)

# Use solar generation only.
data["renewable_sources"] = ["solar"]

# Enable or disable grid export.
data.setdefault("env_kwargs", {})
data["env_kwargs"]["allow_export"] = (
    export.lower() == "true"
)

with open(path, "w") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
PY

    python -m harness sac
}

# 1. Solar only, grid export disabled.
run_experiment "solar_only" false

# 2. Solar only, grid export enabled.
run_experiment "solar_export" true

echo ""
echo "All grid export experiments completed."
