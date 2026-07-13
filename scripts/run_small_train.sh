#!/usr/bin/env bash
set -e

python -m seedmind_experiments.phase2.small.train_small \
    --config configs/small.yaml \
    --output_dir ../seedmind-experiments/phase2/logs/small_run_001