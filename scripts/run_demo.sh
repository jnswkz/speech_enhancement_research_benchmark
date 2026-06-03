#!/usr/bin/env bash
set -euo pipefail

python -m se_research.cli create-demo --out data/demo --samples 12 --duration 2.0
python -m se_research.cli run --config configs/demo_benchmark.yaml
python -m se_research.cli summarize --metrics results/demo_baseline_benchmark/metrics.csv --out results/demo_baseline_benchmark

echo "Demo finished. See results/demo_baseline_benchmark"
