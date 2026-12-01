"""np-h c1x: cross-instrument class 1 (user, 2026-11-30).

The hidden test's class-1 molecules are Enveda timsTOF spectra whose public references were
measured elsewhere. np-h c1 removes only the query spectra and near-copies (cosine >= 0.99), so
the answer often keeps sibling spectra from the same lab (np: other enveda-np-examples rows) or
the same instrument family (nplib: other Orbitrap rows). c1x also removes, per query, every
library row of the answer structure that shares an ingest_lib or an instrument family with any
of the query's spectra. Decoy structures keep their references (asymmetric: the global library
mask cannot be per-query), so c1x is pessimistic for the answer, not leaky.

    python scripts/build_np_h_c1x.py      # -> artifacts/np_h/query_rows_c1x.txt + c1x_stats.csv
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.candidates.library import SpectralLibrary, cosine_greedy  # noqa: E402

EXTRA = ["artifacts/library_ext_massbank", "artifacts/library_ext_gnps"]


def family(s) -> str:
    s = str(s).lower()
    if "tims" in s:
        return "timstof"
    if re.search(r"orbi|q ?exactive|qft|itft|hybrid ft|-ft\b|^ft|fticr|lc-esi-ft", s):
        return "orbitrap"
    if re.search(r"q-?tof|tof|maxis", s):
        return "qtof"
    if re.search(r"qqq|qq\b|-qq|triple", s):
        return "qq"
    if re.search(r"trap|\bit\b|-it\b|qit", s):
        return "trap"
    return "other"


def main() -> None:
    out = Path("artifacts/np_h")
    lib = SpectralLibrary("artifacts/library", EXTRA)
    inst = pq.read_table("data/raw/train.parquet", columns=["instrument_type"]).column(0)
    inst = pd.Series(inst.to_pandas()).map(family).to_numpy(dtype=object)
    ext = [pd.read_parquet(p + "/meta.parquet", columns=["instrument"]).instrument for p in EXTRA]
    fam = np.concatenate([inst] + [e.map(family).to_numpy(dtype=object) for e in ext])
    assert len(fam) == len(lib.meta)
    print("families:", pd.Series(fam).value_counts().to_dict(), flush=True)

    t = pd.read_parquet(out / "test.parquet", columns=["molecule_id", "ionization_mode"])
    qrows = np.array((out / "query_spectra.txt").read_text().split(), dtype=np.int64)
    c1rows = set(map(int, (out / "query_rows.txt").read_text().split()))
    ans = pd.read_csv(out / "answers.csv").set_index("molecule_id")
    by_ik = pd.Series(np.arange(len(lib.ik14_arr))).groupby(lib.ik14_arr).apply(np.array)

    drop, stats = [], []
    for mid, g in pd.DataFrame({"m": t.molecule_id, "r": qrows}).groupby("m", sort=False):
        q = g.r.to_numpy()
        refs = np.array([x for x in by_ik.get(ans.ik14[mid], []) if x not in c1rows], np.int64)
        qfam, qsrc = set(fam[q]), set(lib.src[q])
        same = np.array([fam[x] in qfam or lib.src[x] in qsrc for x in refs], bool)
        keep = refs[~same]
        drop += refs[same].tolist()

        def best(rr, q=q):
            if len(rr) == 0:
                return 0.0
            return max(cosine_greedy(*lib.spectrum(int(a)), *lib.spectrum(int(b)))
                       for a in q for b in rr)  # fmt: skip

        stats.append({"molecule_id": mid, "split": ans.split[mid],
                      "neg": bool((t.ionization_mode[t.molecule_id == mid] == "negative").any()),
                      "qfam": "/".join(sorted(qfam)), "n_c1": len(refs), "n_c1x": len(keep),
                      "best_c1": best(refs), "best_c1x": best(keep)})  # fmt: skip
    allr = np.union1d(np.array(sorted(c1rows), np.int64), np.array(drop, np.int64))
    (out / "query_rows_c1x.txt").write_text("\n".join(map(str, allr.tolist())) + "\n")
    s = pd.DataFrame(stats)
    s.to_csv(out / "c1x_stats.csv", index=False)
    print(f"c1x: {len(c1rows)} c1 rows + {len(drop)} same-lab / same-family answer rows "
          f"-> {len(allr)} rows in query_rows_c1x.txt", flush=True)  # fmt: skip
    s["has_c1"], s["has_c1x"] = s.n_c1 > 0, s.n_c1x > 0
    s["hit_c1"], s["hit_c1x"] = s.best_c1 >= 0.7, s.best_c1x >= 0.7
    print(s.groupby(["split", "neg"])[["has_c1", "has_c1x", "hit_c1", "hit_c1x", "best_c1",
                                       "best_c1x"]].agg(["mean"]).round(3).to_string())  # fmt: skip
    print(s.groupby(["split", "neg"]).size().to_string())


if __name__ == "__main__":
    main()
