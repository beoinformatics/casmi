#!/bin/bash
# Overnight chain (2026-11-22): Kaggle training -> download -> gallery -> curve gate -> report
cd /workspaces/casmi
R=build/morning_report.txt
log() { echo "== $* $(TZ=Europe/Berlin date '+%Y-%m-%d %H:%M') CET" | tee -a $R; }
: > $R
log "waiting for Kaggle run bindewald/casmi26-train-run"
for i in $(seq 1 160); do
  s=$(kaggle kernels status bindewald/casmi26-train-run 2>&1 | tail -1)
  echo "$s" | grep -q -E 'COMPLETE|ERROR|CANCEL' && break
  sleep 300
done
log "Kaggle status: $s"
mkdir -p build/kaggle_out_run
kaggle kernels output bindewald/casmi26-train-run -p build/kaggle_out_run > /dev/null 2>&1
M=build/kaggle_out_run/fragcurvecomb_kg/model.pt
if [ ! -s "$M" ]; then
  log "no model from the long run; using the speed-test model"
  M=build/kaggle_out_speed/fragcurvecomb_speed/model.pt
fi
mkdir -p artifacts/models/fragcurvecomb_kg && cp "$M" artifacts/models/fragcurvecomb_kg/model.pt
cp build/kaggle_out_run/fragcurvecomb_kg/train.log artifacts/models/fragcurvecomb_kg/ 2>/dev/null
echo "--- training log (Kaggle) ---" >> $R
grep -v -i warning build/kaggle_out_run/fragcurvecomb_kg/train.log 2>/dev/null | tail -40 >> $R
log "gallery page"
python scripts/viz_physics_failures.py --n 4 --curve artifacts/models/fragcurvecomb_kg/model.pt \
  --out build/viz/physics_failures_curvemodel_kg.html >> $R 2>&1
log "curve gate (all queries)"
python scripts/curve_gate.py --model artifacts/models/fragcurvecomb_kg/model.pt --workers 3 \
  --out artifacts/cmp/curve_gate_kg.parquet > build/curve_gate_kg.log 2>&1
grep -v -i warning build/curve_gate_kg.log | tail -9 >> $R
log "within-formula ranking (physics alone / shipped 024 form)"
python scripts/report_gate_shipped.py artifacts/cmp/curve_gate_kg.parquet curve >> $R 2>&1
log "done"
