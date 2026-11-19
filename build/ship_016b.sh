#!/bin/bash
# 016b = 016 + full-DB fill for slots the restricted pool cannot fill
set -e
cd /workspaces/casmi
cd_=build/kaggle_code
rm -rf $cd_/code && mkdir -p $cd_/code
(cd /workspaces/casmi && find casmi -name '*.py' -not -path '*/__pycache__/*' | while read f; do mkdir -p $cd_/code/$(dirname $f); cp $f $cd_/code/$f; done)
stamp=stamp-$(date +%s).txt; echo $stamp > $cd_/code/$stamp
grep -q "keep_mask" $cd_/code/casmi/pipeline.py
kaggle datasets version -p $cd_ --dir-mode zip -m "016b: lift db_keep for unfillable slots" | tail -1
for i in $(seq 1 60); do kaggle datasets files bindewald/casmi26-code --page-size 500 2>/dev/null | grep -q $stamp && break; sleep 30; done
kaggle datasets files bindewald/casmi26-code --page-size 500 | grep -q $stamp || { echo "code dataset not live"; exit 1; }
echo "== code live $(TZ=Europe/Berlin date +%H:%M) CET"
po=$(kaggle kernels push -p build/kaggle_kernel 2>&1 | tail -1); echo "$po"
V=$(echo "$po" | grep -o 'version [0-9]*' | awk '{print $2}'); [ -n "$V" ] || { echo 'push failed'; exit 1; }
for i in $(seq 1 60); do s=$(kaggle kernels status bindewald/casmi26-inference 2>&1 | tail -1); echo "$s" | grep -q -E 'COMPLETE|ERROR|CANCEL' && break; sleep 180; done
echo "== kernel: $s $(TZ=Europe/Berlin date +%H:%M) CET"
rm -rf build/out_016b && mkdir -p build/out_016b
kaggle kernels output bindewald/casmi26-inference -p build/out_016b >/dev/null 2>&1 || true
grep -o '"data":"[^"]*' build/out_016b/casmi26-inference.log | grep -E "restricted|STRICT|filled|molecules in|Error|error" | tail -8
echo "$s" | grep -q COMPLETE || exit 1
for t in 1 2 3; do
  r=$(timeout 120 kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k bindewald/casmi26-inference -v $V -f submission.csv -m "016b = 016 + full-DB fill for slots the train ∪ COCONUT pool cannot fill (016 threw on hidden test)" 2>&1 | tail -2)
  echo "$r"; echo "$r" | grep -q "Submission ref" && break; sleep 300
done
ref=$(echo "$r" | grep -o "ref: [0-9]*" | awk '{print $2}'); echo "== submitted $ref v$V $(TZ=Europe/Berlin date '+%d %H:%M') CET"
[ -n "$ref" ] || exit 1
for i in $(seq 1 72); do
  x=$(timeout 60 kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra --csv 2>/dev/null | grep "^$ref,")
  echo "$x" | grep -q -E 'COMPLETE|ERROR' && { echo "$x"; exit 0; }
  sleep 300
done; echo "timeout: $x"
