#!/bin/bash
# D2 (physics cosine + learned corrections, frag-select) vs D
cd /workspaces/casmi
python scripts/evaluate.py --predictor learned --cfg '{"model": "artifacts/models/peakatom_D2", "prior_weight": 0.1, "library_extra": ["artifacts/library_ext_massbank", "artifacts/library_ext_gnps"], "db_keep": ["in_train", "in_coconut"], "diag_windows": "artifacts/cmp/peakatom_D2.parquet"}' --splits np_holdout nplib_holdout --conditions c2 --workers 1 --max-queries-per-split 300 --out artifacts/cmp --tag _peakatom_D2 > build/gate_peakatom_D2.log 2>&1
grep "c2 done" build/gate_peakatom_D2.log
