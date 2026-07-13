#!/usr/bin/env bash
set -e

python -m seedmind_experiments.phase1.micro.train_micro \
    --config configs/micro.yaml \
    --output_dir ../seedmind-experiments/phase1/logs/micro_run_001