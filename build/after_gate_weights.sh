#!/bin/bash
# After the curve gate: shipped form at physics weights 0.5 / 1 / 2 (2026-11-22)
cd /workspaces/casmi
R=build/morning_report.txt
until grep -q "^== done" $R; do sleep 60; done
echo "== physics weight sweep (shipped form), $(TZ=Europe/Berlin date '+%H:%M') CET" >> $R
for w in 0.5 1 2; do python scripts/report_gate_shipped.py artifacts/cmp/curve_gate_kg.parquet curve --w $w 2>&1 | grep -v -i warning >> $R; done
echo "== weights done" >> $R
