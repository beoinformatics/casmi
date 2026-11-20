#!/bin/bash
# Strictly sequential (one heavy job at a time): wait for the count-model runs, then gates F, G, E,
# their comparisons, then the overnight version reruns.
cd /workspaces/casmi
export OMP_NUM_THREADS=6
idle=0
until [ $idle -ge 3 ]; do
  if pgrep -f "[c]ount_model.py" >/dev/null; then idle=0; else idle=$((idle+1)); fi
  sleep 60
done
gate() { python scripts/evaluate.py --predictor learned --cfg "{\"model\": \"artifacts/models/peakatom_$1\", \"prior_weight\": 0.1, \"library_extra\": [\"artifacts/library_ext_massbank\", \"artifacts/library_ext_gnps\"], \"db_keep\": [\"in_train\", \"in_coconut\"], \"diag_windows\": \"artifacts/cmp/peakatom_$1.parquet\"}" --splits np_holdout nplib_holdout --conditions c2 --workers 1 --max-queries-per-split 300 --out artifacts/cmp --tag _peakatom_$1 > build/gate_peakatom_$1.log 2>&1; echo "$1: $(grep 'c2 done' build/gate_peakatom_$1.log) $(TZ=Europe/Berlin date +%H:%M) CET"; }
for R in G F E; do gate $R; done
for x in "v2 D G" "v2 D F" "v2 D E"; do echo "== $x"; python scripts/compare_peakatom.py $x; done
bash build/rerun_versions.sh > build/rerun/run.log 2>&1
cat build/rerun/run.log
