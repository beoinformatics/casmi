#!/bin/bash
# Strictly sequential (one heavy job at a time): gates G, F, E (each retried once if its diag
# parquet is missing, i.e. it was killed), their comparisons, then the overnight version reruns.
# Start it only when no other heavy job runs.
cd /workspaces/casmi
export OMP_NUM_THREADS=6
gate() { python scripts/evaluate.py --predictor learned --cfg "{\"model\": \"artifacts/models/peakatom_$1\", \"prior_weight\": 0.1, \"library_extra\": [\"artifacts/library_ext_massbank\", \"artifacts/library_ext_gnps\"], \"db_keep\": [\"in_train\", \"in_coconut\"], \"diag_windows\": \"artifacts/cmp/peakatom_$1.parquet\"}" --splits np_holdout nplib_holdout --conditions c2 --workers 1 --max-queries-per-split 300 --out artifacts/cmp --tag _peakatom_$1 > build/gate_peakatom_$1.log 2>&1; }
for R in G F E; do
  for try in 1 2; do
    [ -s artifacts/cmp/peakatom_$R.parquet ] && break
    echo "$R: try $try $(TZ=Europe/Berlin date +%H:%M) CET (free $(free -m | awk '/Mem/{print $7}') MB)"
    gate $R
  done
  echo "$R: $([ -s artifacts/cmp/peakatom_$R.parquet ] && echo ok || echo FAILED) $(grep 'c2 done' build/gate_peakatom_$R.log) $(TZ=Europe/Berlin date +%H:%M) CET"
done
for x in "v2 D G" "v2 D F" "v2 D E"; do echo "== $x"; python scripts/compare_peakatom.py $x; done
bash build/rerun_versions.sh > build/rerun/run.log 2>&1
cat build/rerun/run.log
