"""Do-nothing job for scripts/runpod_train.py: create a pod and upload data now, train later with
--reuse-pod (rsync then sends only what changed)."""

import argparse

argparse.ArgumentParser().parse_known_args()
print("done in 0 s", flush=True)
