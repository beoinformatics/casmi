#!/bin/bash
# Dphys (D + physics-ranked fragments + log-weight input) vs D
cd /workspaces/casmi
python scripts/evaluate.py --predictor learned --cfg '{"model": "artifacts/models/peakatom_Dphys", "prior_weight": 0.1, "library_extra": ["artifacts/library_ext_massbank", "artifacts/library_ext_gnps"], "db_keep": ["in_train", "in_coconut"], "diag_windows": "artifacts/cmp/peakatom_Dphys.parquet"}' --splits np_holdout nplib_holdout --conditions c2 --workers 1 --max-queries-per-split 300 --out artifacts/cmp --tag _peakatom_Dphys > build/gate_peakatom_Dphys.log 2>&1
grep "c2 done" build/gate_peakatom_Dphys.log
