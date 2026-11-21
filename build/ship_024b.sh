#!/bin/bash
# 024 rerun with physics_weight 0.5 (user, 2026-11-21): kernel cfg only; datasets from 024 unchanged
cd /workspaces/casmi
CFG=$(cat build/cfg_024b.json)
MODELS="physics_v1 peakatom_Dphys peakatom_E peakatom_C peakatom_D peakatom_v2 mergedz_judge gpu6_fam_pool cleavage_v4 proton_v1 cleave_v1"
log() { echo "== $* $(TZ=Europe/Berlin date +%H:%M) CET"; }
python scripts/package_kaggle.py --skip-artifacts --models-dataset --models $MODELS --fusion fusion_v2 --sources casmi26-libext --cfg "$CFG" > build/package_024b.log 2>&1 || { log "package failed"; tail -5 build/package_024b.log; exit 1; }
python scripts/check_kernel_cfg.py learned || { log "kernel cfg is not learned"; exit 1; }
grep -q model2 build/kaggle_kernel/inference.ipynb || { log "no model2 in kernel cfg"; exit 1; }
grep -q 'physics_weight[^0-9]*0.5' build/kaggle_kernel/inference.ipynb || { log "physics_weight 0.5 not in kernel cfg"; exit 1; }
po=$(kaggle kernels push -p build/kaggle_kernel 2>&1 | tail -1); echo "$po"
V=$(echo "$po" | grep -o 'version [0-9]*' | awk '{print $2}'); [ -n "$V" ] || { log "push failed"; exit 1; }
log "pushed v$V"
for i in $(seq 1 90); do s=$(kaggle kernels status bindewald/casmi26-inference 2>&1 | tail -1); echo "$s" | grep -q -E 'COMPLETE|ERROR|CANCEL' && break; sleep 120; done
log "kernel v$V: $s"
mkdir -p build/out_024b; kaggle kernels output bindewald/casmi26-inference -p build/out_024b >/dev/null 2>&1 || true
grep -o '"data":"[^"]*' build/out_024b/casmi26-inference.log | grep -E "second model|physics rescore|lists filled|molecules in|Error" | tail -4
echo "$s" | grep -q COMPLETE || exit 1
echo $V > build/kernel_024b.version
log "024 kernel v$V COMPLETE"
