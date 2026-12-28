#!/usr/bin/env bash
# Train research runs one after another, then evaluate best.pt and last.pt on dev_val and held-out.
#   bash research/queue.sh configs/research/R01_cosine.yaml configs/research/R00_baseline_seed43.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
for cfg in "$@"; do
  name=$(grep '^name:' "$cfg" | awk '{print $2}')
  if [ -e "experiments/$name/last.pt" ]; then echo "exists: $name, skipping training"; else
    $PY src/train.py --config "$cfg" > "results/research/logs/$name.train.log" 2>&1; fi
  (cd research && $PY eval_full.py --runs "$name" --checkpoint last.pt --id "$name" > "../results/research/logs/$name.eval.log" 2>&1 \
   && $PY eval_full.py --runs "$name" --checkpoint best.pt --id "$name" >> "../results/research/logs/$name.eval.log" 2>&1)
  echo "done $name"
done
