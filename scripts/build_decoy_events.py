"""Decoy events for ranking training (v7): isomers scored against the TRUE molecule's spectra.

For --structures training molecules of an event set (artifacts/fragevents_full), pick --decoys
isomers with the same formula from the candidate pool (train U COCONUT, as at inference; no
validation structures, not the molecule itself), and build their fragment events with
build_fragment_events.one_structure on the true molecule's spectra (the same spectrum rows as in
the event set). Same columns as the event set plus ``query`` (the true molecule's ik14): the
ranking loss compares, per spectrum row, the true molecule's likelihood with its decoys'.

Output: <out>/molecules.parquet (decoy ik14, smiles), <out>/queries.parquet (query, decoy ik14),
<out>/events/part_*.parquet. Resumable (done_*.txt per chunk).

    python scripts/build_decoy_events.py --structures 20000 --decoys 4 --workers 6
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).parent))
import build_fragment_events as bfe  # noqa: E402
from build_fragment_table import init  # noqa: E402

from casmi.candidates.library import SpectralLibrary  # noqa: E402


def pick(events: Path, n: int, k: int, seed: int) -> pd.DataFrame:
    db = pd.read_parquet("artifacts/db/candidates.parquet", columns=["ik14", "smiles", "formula", "in_train", "in_coconut"])
    val = set(pd.read_parquet("artifacts/splits/structures.parquet").ik14)
    pool = db[(db.in_train | db.in_coconut) & ~db.ik14.isin(val)]
    by_f = pool.groupby("formula")
    mol = pd.read_parquet(events / "molecules.parquet")
    mol["formula"] = mol.ik14.map(db.set_index("ik14").formula)
    cnt = pool.formula.value_counts()
    mol = mol[mol.formula.map(cnt).fillna(0) >= k + 1]
    rng = np.random.default_rng(seed)
    mol = mol.iloc[rng.permutation(len(mol))[:n]]
    rows = []
    for ik, f in zip(mol.ik14, mol.formula):
        g = by_f.get_group(f)
        g = g[g.ik14 != ik]
        for j in rng.choice(len(g), min(k, len(g)), replace=False):
            rows.append((ik, g.ik14.iloc[j], g.smiles.iloc[j]))
    return pd.DataFrame(rows, columns=["query", "ik14", "smiles"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="artifacts/fragevents_full")
    ap.add_argument("--structures", type=int, default=20000)
    ap.add_argument("--decoys", type=int, default=4)
    ap.add_argument("--max-spectra", type=int, default=6, help="true spectra used per molecule")
    ap.add_argument("--neg", type=int, default=10)
    ap.add_argument("--min-neg", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--recycle", type=int, default=250)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--out", default="artifacts/decoyevents")
    a = ap.parse_args()
    ev, out = Path(a.events), Path(a.out)
    (out / "events").mkdir(parents=True, exist_ok=True)
    qf = out / "queries.parquet"
    if qf.exists():
        q = pd.read_parquet(qf)
    else:
        q = pick(ev, a.structures, a.decoys, a.seed)
        q.to_parquet(qf)
        q.drop_duplicates("ik14")[["ik14", "smiles"]].to_parquet(out / "molecules.parquet")
    print(f"{q['query'].nunique()} molecules, {len(q)} decoys", flush=True)

    # the true molecules' spectrum rows (as used in the event set)
    want = set(q["query"])
    files = sorted(str(f) for f in (ev / "events").glob("*part_*.parquet"))
    t = ds.dataset(files, format="parquet").to_table(
        columns=["ik14", "row", "adduct"], filter=ds.field("ik14").isin(list(want))
    )
    sp = t.to_pandas().drop_duplicates(["ik14", "row"])
    sp = sp.groupby("ik14").head(a.max_spectra)
    lib = SpectralLibrary("artifacts/library")
    meta = lib.meta.iloc[: lib.n_main]
    ce = pd.read_parquet("artifacts/ce_inst_cache.parquet", columns=["ce"]).ce.to_numpy()
    spec_of = {ik: list(zip(g.row.tolist(), g.adduct.tolist())) for ik, g in sp.groupby("ik14")}
    print(f"{len(sp)} true spectra", flush=True)
    prec = meta.precursor_mz.to_numpy()
    pos = (meta.ionization_mode == "positive").to_numpy()
    del t, sp, meta  # workers fork from this process: keep it small
    import gc

    gc.collect()

    done = {x for f in (out / "events").glob("done_*.txt") for x in f.read_text().split()}
    todo = q[~(q["query"] + ":" + q.ik14).isin(done)]

    def jobs():
        for n, (qi, ik, smi) in enumerate(zip(todo["query"], todo.ik14, todo.smiles)):
            g = spec_of.get(qi)
            if g is None:
                continue
            s = []
            for r, ad in g:
                mz, it = lib.spectrum(int(r))
                s.append(
                    (int(r), np.array(mz, float), np.array(it, float), bool(pos[r]),
                     float(prec[r]), float(ce[r]), ad)
                )  # fmt: skip
            yield f"{qi}:{ik}", smi, s, a.neg, a.min_neg, a.seed * 10**6 + n

    n0 = len(list((out / "events").glob("done_*.txt")))
    frames, fin, t0 = [], [], time.time()

    def flush(n):
        if frames:
            pd.concat(frames).to_parquet(out / "events" / f"part_{n:05d}.parquet")
        (out / "events" / f"done_{n:05d}.txt").write_text("\n".join(fin))

    with Pool(a.workers, initializer=init, initargs=(a.phys,), maxtasksperchild=a.recycle) as pool:
        for i, (key, d) in enumerate(pool.imap_unordered(bfe.one_structure, jobs(), 4), 1):
            fin.append(key)
            if d is not None:
                qi, ik = key.split(":")
                d["ik14"], d["query"] = ik, qi
                frames.append(d)
            if i % a.chunk == 0:
                flush(n0 + i // a.chunk)
                frames, fin = [], []
                print(f"  {i}/{len(todo)} decoys, {time.time() - t0:.0f} s", flush=True)
    flush(n0 + 10**4)
    print(f"done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
