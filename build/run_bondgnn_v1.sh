cd /workspaces/casmi
for i in $(seq 1 24); do python scripts/runpod_train.py --cloud ALL --gpus "NVIDIA RTX PRO 4500 Blackwell,NVIDIA RTX PRO 4000 Blackwell,NVIDIA GeForce RTX 4090,NVIDIA GeForce RTX 5090,NVIDIA L40S,NVIDIA RTX A5000,NVIDIA GeForce RTX 3090,NVIDIA L4,NVIDIA A40,NVIDIA RTX A6000" --min-vcpu 16 --disk-gb 40 --max-hours 2.5 --script scripts/train_bond_gnn.py --upload artifacts/library/peaks.npz artifacts/library/meta.parquet artifacts/library/structures.parquet artifacts/library/config.json artifacts/cleave/labels_all.parquet --out artifacts/models/bondgnn_v1 --script-args "--events /tmp/bond_events --spectra 400000 --build-workers 14 --epochs 20 --batch 64 --max-minutes 100" > build/bondgnn_v1.log 2>&1
if grep -q "downloaded to" build/bondgnn_v1.log; then break; fi
grep -q "no GPU available" build/bondgnn_v1.log || break
sleep 300; done; tail -5 build/bondgnn_v1.log
