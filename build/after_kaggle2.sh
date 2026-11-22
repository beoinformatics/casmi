#!/bin/bash
# Overnight chain, part 2 (2026-11-22): gallery + curve gate with the Kaggle speed-test model
# (best comb head; the long run's comb head overfitted, see its log), then the report.
cd /workspaces/casmi
R=build/morning_report.txt
M=artifacts/models/fragcurvecomb_speed/model.pt
log() { echo "== $* $(TZ=Europe/Berlin date '+%Y-%m-%d %H:%M') CET" | tee -a $R; }
log "switched to the speed-test model ($M): long run best epoch 7 curve 3.092 / comb 0.863, speed test curve 3.093 / comb 0.844"
log "gallery page"
python scripts/viz_physics_failures.py --n 4 --curve $M --out build/viz/physics_failures_curvemodel_kg.html >> $R 2>&1
log "curve gate (all queries)"
python scripts/curve_gate.py --model $M --workers 3 --out artifacts/cmp/curve_gate_kg.parquet > build/curve_gate_kg.log 2>&1
grep -v -i warning build/curve_gate_kg.log | tail -9 >> $R
log "within-formula ranking (physics alone / shipped 024 form)"
python scripts/report_gate_shipped.py artifacts/cmp/curve_gate_kg.parquet curve >> $R 2>&1
log "done"
