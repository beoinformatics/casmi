#!/bin/bash
# fusion retrained on the restricted pool (train ∪ COCONUT), same recipe as fusion_v2; then
# validation of fusion_v2 vs fusion_v3pool, both on the restricted pool
set -e
cd /workspaces/casmi
O=artifacts/fus3
A="--analog artifacts/analog_ext --analog-exact 300 --generate --fwd-model artifacts/models/cleavage_v4 --proton-model artifacts/models/proton_v1 --cleave-model artifacts/models/cleave_v1 --library-extra artifacts/library_ext_massbank artifacts/library_ext_gnps --model artifacts/models/gpu6_fam_pool --db-keep in_train in_coconut"
echo "== pool $(TZ=Europe/Berlin date +%H:%M)"
python scripts/build_fusion_pool.py --n 800 --conditions c2 c1 $A --resume --out $O/fusion/pool.parquet 2>&1 | grep -v Warning | tail -3
echo "== nptune $(TZ=Europe/Berlin date +%H:%M)"
python scripts/build_fusion_data.py --splits np_tune --conditions c1 c2 $A --resume --out $O/fusion/nptune.parquet 2>&1 | grep -v Warning | tail -3
echo "== train $(TZ=Europe/Berlin date +%H:%M)"
python scripts/train_fusion.py --data $O/fusion/pool.parquet $O/fusion/nptune.parquet --folds 5 --leaves 15 --min-leaf 20 --monotone-doc --out artifacts/models/fusion_v3pool 2>&1 | tail -6
for M in fusion_v3pool fusion_v2; do
  echo "== eval $M $(TZ=Europe/Berlin date +%H:%M)"
  python scripts/evaluate.py --predictor fusion --cfg "{\"model\": \"artifacts/models/gpu6_fam_pool\", \"prior_weight\": 0.1, \"fwd_model\": \"artifacts/models/cleavage_v4\", \"fwd_weight\": 0.15, \"frag_weight\": 0.1, \"rerank_max_heavy\": 45, \"rerank_adducts\": [\"[M+H]+\", \"[M-H]-\"], \"library_extra\": [\"artifacts/library_ext_massbank\", \"artifacts/library_ext_gnps\"], \"analog\": \"artifacts/analog_ext\", \"analog_exact\": 300, \"generate\": true, \"proton_model\": \"artifacts/models/proton_v1\", \"cleave_model\": \"artifacts/models/cleave_v1\", \"fusion\": \"artifacts/models/$M\", \"db_keep\": [\"in_train\", \"in_coconut\"]}" --splits np_holdout nplib_holdout --conditions c2 --workers 1 --max-queries-per-split 300 --out $O/eval --tag _${M}_pool 2>&1 | grep -v Warning | tail -12
done
echo "== done $(TZ=Europe/Berlin date +%H:%M)"
