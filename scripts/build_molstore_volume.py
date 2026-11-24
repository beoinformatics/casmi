"""Build the depth-2 peak-fragment molstore on the casmi-data network volume, on a CPU pod
(user, 2026-11-24: build once and keep it; GPU pods then only copy it and train).

Same parameters as the Dcut-d2 runs (depth 2, 512 slots, physics-weight selection by the bond
barriers), heaviest chunks first; chunks already on the volume (uploaded from the local partial
copy) are skipped. At the end every chunk is checked (done marker + all arrays) and a report is
written to --out.

    python scripts/build_molstore_volume.py --out artifacts/molstore_build \
        --dest /workspace/molstore_d2_512 --workers 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.models.molstore import build  # noqa: E402

ARRAYS = {
    "valid",
    "atom_off",
    "edge_off",
    "frag_off",
    "mem_off",
    "x",
    "edges",
    "mass",
    "depth",
    "mem",
    "logw",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dest", default="/workspace/molstore_d2_512")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--select", default="artifacts/cleave/bond_barriers")
    a = ap.parse_args()
    t0 = time.time()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dest = Path(a.dest)
    # partial copies (a source pod ended mid-transfer, 2026-11-24): a chunk folder may hold the
    # done marker without all its arrays (rsync copies alphabetically). Remove such folders so
    # they are rebuilt instead of skipped.
    import shutil

    need = ARRAYS - {"logw"}
    removed = 0
    for c in sorted(dest.glob("chunk_*")) if dest.exists() else []:
        if not (c / "done").exists() or not need <= {p.stem for p in c.glob("*.npy")}:
            shutil.rmtree(c)
            removed += 1
    have = sorted(p.name for p in dest.glob("chunk_*")) if dest.exists() else []
    print(f"{len(have)} complete chunks on the volume; removed {removed} incomplete", flush=True)
    build(a.db, str(dest), a.workers, 512, select=a.select, depth=2, heavy_first=True)

    def incomplete():
        chunks = sorted(dest.glob("chunk_*"))
        bad = [
            c.name
            for c in chunks
            if not (c / "done").exists()
            or not (ARRAYS - {"logw"}) <= {p.stem for p in c.glob("*.npy")}
        ]
        return chunks, bad + [f"missing {143 - len(chunks)}"] * (len(chunks) < 143)

    # chunks uploaded from the local copy may still be arriving: wait for them (<= 90 min)
    for _ in range(90):
        chunks, bad = incomplete()
        if not bad:
            break
        print(f"waiting for {len(bad)} chunks: {bad[:3]}", flush=True)
        time.sleep(60)
    info = json.loads((dest / "info.json").read_text())
    msg = (
        f"store {dest}: {len(chunks)} chunks, incomplete {len(bad)} {bad[:5]}, info {info}; "
        f"{time.time() - t0:.0f} s"
    )
    print(msg, flush=True)
    (Path(a.out) / "report.txt").write_text(msg + "\n")
    if bad:
        raise SystemExit("incomplete chunks")


if __name__ == "__main__":
    main()
