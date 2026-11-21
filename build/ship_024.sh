#!/bin/bash
# 024 = D + Dphys (equal-weight z-sum) + physics rescore: datasets + kernel run; submit after the kernel log is checked (user, 2026-11-21)
cd /workspaces/casmi
COMP=enveda-CASMI26-molecule-id-mass-spectra
CFG=$(cat build/cfg_024.json)
MODELS="physics_v1 peakatom_Dphys peakatom_E peakatom_C peakatom_D peakatom_v2 mergedz_judge gpu6_fam_pool cleavage_v4 proton_v1 cleave_v1"
log() { echo "== $* $(TZ=Europe/Berlin date +%H:%M) CET"; }
python scripts/package_kaggle.py --skip-artifacts --models-dataset --models $MODELS --fusion fusion_v2 --sources casmi26-libext --cfg "$CFG" > build/package_024.log 2>&1 || { log "package failed"; tail -5 build/package_024.log; exit 1; }
ls build/kaggle_models/models/physics_v1/variants.json build/kaggle_models/models/peakatom_D/model.pt build/kaggle_models/models/peakatom_Dphys/model.pt build/kaggle_models/models/peakatom_Dphys/bond_barriers.parquet || exit 1
ms=stamp-$(date +%s).txt; echo $ms > build/kaggle_models/models/$ms
kaggle datasets version -p build/kaggle_models --dir-mode zip -m "models: + peakatom_Dphys" | tail -1
for i in $(seq 1 60); do kaggle datasets files bindewald/casmi26-models --page-size 500 2>/dev/null | grep -q $ms && break; sleep 30; done
kaggle datasets files bindewald/casmi26-models --page-size 500 | grep -q $ms || { log "models dataset not live"; exit 1; }
log "models live"
cd_=build/kaggle_code; rm -rf $cd_/code && mkdir -p $cd_/code
find casmi -name '*.py' -not -path '*/__pycache__/*' | while read f; do mkdir -p $cd_/code/$(dirname $f); cp $f $cd_/code/$f; done
ls $cd_/code/casmi/physics.py $cd_/code/casmi/candidates/physrank.py || exit 1
stamp=stamp-$(date +%s).txt; echo $stamp > $cd_/code/$stamp
kaggle datasets version -p $cd_ --dir-mode zip -m "code: second scoring model (model2)" | tail -1
for i in $(seq 1 60); do kaggle datasets files bindewald/casmi26-code --page-size 500 2>/dev/null | grep -q $stamp && break; sleep 30; done
kaggle datasets files bindewald/casmi26-code --page-size 500 | grep -q $stamp || { log "code dataset not live"; exit 1; }
log "code live"
python scripts/check_kernel_cfg.py learned || { log "kernel cfg is not learned"; exit 1; }
grep -q model2 build/kaggle_kernel/inference.ipynb || { log "no model2 in kernel cfg"; exit 1; }
po=$(kaggle kernels push -p build/kaggle_kernel 2>&1 | tail -1); echo "$po"
V=$(echo "$po" | grep -o 'version [0-9]*' | awk '{print $2}'); [ -n "$V" ] || { log "push failed"; exit 1; }
for i in $(seq 1 90); do s=$(kaggle kernels status bindewald/casmi26-inference 2>&1 | tail -1); echo "$s" | grep -q -E 'COMPLETE|ERROR|CANCEL' && break; sleep 120; done
log "kernel v$V: $s"
mkdir -p build/out_024; kaggle kernels output bindewald/casmi26-inference -p build/out_024 >/dev/null 2>&1 || true
grep -o '"data":"[^"]*' build/out_024/casmi26-inference.log | grep -E "second model|physics rescore|lists filled|molecules in|Error" | tail -4
echo "$s" | grep -q COMPLETE || exit 1
log "024 kernel v$V COMPLETE; submit later with: kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k bindewald/casmi26-inference -v $V -f submission.csv -m \"023 = peak-fragment D + physics rescore (counted ion variants)\""
echo $V > build/kernel_024.version
