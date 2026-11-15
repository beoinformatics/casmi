"""No-op driver: used with runpod_train.py to seed or refresh the network volume (upload only).

python scripts/runpod_train.py --script scripts/pod_sync.py --volume-id ... --upload ... --keep
"""

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="")
ap.parse_args()
print("done in pod_sync", flush=True)
