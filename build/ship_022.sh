#!/bin/bash
# 022 = physics only (user decision 2026-11-20: submit regardless of gate / parity)
cd /workspaces/casmi
COMP=enveda-CASMI26-molecule-id-mass-spectra
CFG=$(cat build/cfg_022.json)
MODELS="physics_v1 peakatom_E peakatom_C peakatom_D peakatom_v2 mergedz_judge gpu6_fam_pool cleavage_v4 proton_v1 cleave_v1"
log() { echo "== $* $(TZ=Europe/Berlin date +%H:%M) CET"; }
python scripts/package_kaggle.py --skip-artifacts --models-dataset --models $MODELS --fusion fusion_v2 --sources casmi26-libext --cfg "$CFG" > build/package_022.log 2>&1 || { log "package failed"; tail -5 build/package_022.log; exit 1; }
ls build/kaggle_models/models/physics_v1/ || exit 1
ms=stamp-$(date +%s).txt; echo $ms > build/kaggle_models/models/$ms
kaggle datasets version -p build/kaggle_models --dir-mode zip -m "models: + physics_v1" | tail -1
for i in $(seq 1 60); do kaggle datasets files bindewald/casmi26-models --page-size 500 2>/dev/null | grep -q $ms && break; sleep 30; done
kaggle datasets files bindewald/casmi26-models --page-size 500 | grep -q $ms || { log "models dataset not live"; exit 1; }
log "models live"
cd_=build/kaggle_code; rm -rf $cd_/code && mkdir -p $cd_/code
find casmi -name '*.py' -not -path '*/__pycache__/*' | while read f; do mkdir -p $cd_/code/$(dirname $f); cp $f $cd_/code/$f; done
ls $cd_/code/casmi/physics.py $cd_/code/casmi/candidates/physrank.py || exit 1
stamp=stamp-$(date +%s).txt; echo $stamp > $cd_/code/$stamp
kaggle datasets version -p $cd_ --dir-mode zip -m "code: physics-only ranker" | tail -1
for i in $(seq 1 60); do kaggle datasets files bindewald/casmi26-code --page-size 500 2>/dev/null | grep -q $stamp && break; sleep 30; done
kaggle datasets files bindewald/casmi26-code --page-size 500 | grep -q $stamp || { log "code dataset not live"; exit 1; }
log "code live"
python scripts/check_kernel_cfg.py physics || { log "kernel cfg is not physics"; exit 1; }
po=$(kaggle kernels push -p build/kaggle_kernel 2>&1 | tail -1); echo "$po"
V=$(echo "$po" | grep -o 'version [0-9]*' | awk '{print $2}'); [ -n "$V" ] || { log "push failed"; exit 1; }
for i in $(seq 1 90); do s=$(kaggle kernels status bindewald/casmi26-inference 2>&1 | tail -1); echo "$s" | grep -q -E 'COMPLETE|ERROR|CANCEL' && break; sleep 120; done
log "kernel v$V: $s"
mkdir -p build/out_022; kaggle kernels output bindewald/casmi26-inference -p build/out_022 >/dev/null 2>&1 || true
grep -o '"data":"[^"]*' build/out_022/casmi26-inference.log | grep -E "physics ranker|lists filled|molecules in|Error" | tail -4
echo "$s" | grep -q COMPLETE || exit 1
for t in 1 2 3; do
  r=$(timeout 120 kaggle competitions submit $COMP -k bindewald/casmi26-inference -v $V -f submission.csv -m "022 = physics only: training-free fragment counts x bond barriers (no learned ranker)" 2>&1 | tail -2)
  echo "$r"; echo "$r" | grep -q "Submission ref" && break; sleep 300
done
ref=$(echo "$r" | grep -o "ref: [0-9]*" | awk '{print $2}'); [ -n "$ref" ] || { log "submit failed"; exit 1; }
log "submitted 022 ref $ref v$V"
for i in $(seq 1 60); do x=$(timeout 60 kaggle competitions submissions $COMP --csv 2>/dev/null | grep "^$ref,"); echo "$x" | grep -q -E 'COMPLETE|ERROR' && break; sleep 300; done
log "022 result: $(echo "$x" | cut -d, -f5,6)"
