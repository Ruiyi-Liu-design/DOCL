#!/usr/bin/env bash
#SBATCH --job-name=docl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the DOCL project root}"
exec "${PYTHON:-python}" -B run_unified_benchmark.py --device cuda "$@"
