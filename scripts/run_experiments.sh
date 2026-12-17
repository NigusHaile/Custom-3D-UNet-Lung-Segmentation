#!/usr/bin/env bash
# Train, validate and compare E1-E4. Finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -d dataset/cache ] || python src/data_audit.py --cache
python scripts/augmentation_demo.py

EXPERIMENTS="E1_plain_unet E2_residual_unet E3_residual_attention_unet E4_cr3d_unet"

for e in $EXPERIMENTS; do
  [ -f "experiments/$e/train_summary.json" ] || python src/train.py --config "configs/experiments/$e.yaml"
  python src/validate.py --run "experiments/$e"
done

python src/compare.py --baseline E1_plain_unet --runs $(for e in $EXPERIMENTS; do echo "experiments/$e"; done)
