#!/bin/bash
# Full multi-energy training on the kept pod once the upload round has finished (2026-11-22)
cd /workspaces/casmi
while kill -0 3884222 2>/dev/null; do sleep 30; done
python scripts/runpod_train.py --reuse-pod 3jfplpscuzzakf --volume-id "" --data-center "" \
  --script scripts/train_fragcurve.py --out artifacts/models/fragcurvecomb_full --max-hours 9 \
  --upload artifacts/fragevents_full artifacts/spectrum_quality.parquet \
  --script-args "--events artifacts/fragevents_full --neg-keep 0.2 --epochs 15 --patience 3 --curriculum 2 --comb-weight 1 --mol-weight --threads 16 --device cuda --max-minutes 450 --quality artifacts/spectrum_quality.parquet"
