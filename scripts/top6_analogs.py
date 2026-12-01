"""Analog evidence for the np-h c1 cases where the public stack has #1 and 026r has the answer at
ranks 2-6 (build/top6_public_ranks.csv; 2026-11-29, diagnostic).

Per case: the query's spectral analogs (artifacts/analog_ext, modified-cosine re-scored, +-200 Da;
library rows of the query spectra and their copies masked = np-h c1), excluding the answer and our
#1 candidate themselves. Then Morgan-2 Tanimoto of the answer vs our #1 to those analogs: the
similarity-weighted vote (sim ** 4), Tanimoto to the best analog, and the max. Also each one's own
best library similarity (their own reference spectra, if any).
Question: do the query's library neighbours resemble the answer more than our wrong #1?

    python scripts/top6_analogs.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import io
from casmi.candidates.analog import AnalogConfig, AnalogIndex, vote_features
from casmi.candidates.library import SpectralLibrary, load_structures

EXTRA = ["artifacts/library_ext_massbank", "artifacts/library_ext_gnps"]


def main() -> None:
    o = pd.read_csv("build/top6_public_ranks.csv")
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    ans = pd.read_csv("artifacts/np_h/answers.csv").set_index("molecule_id")
    qid = w[w.is_answer].drop_duplicates("ik14").set_index("ik14").qid
    top = {}
    for m in o.mol:
        g = w[w.qid == qid[ans.ik14[m]]].sort_values("final", ascending=False)
        top[m] = g.ik14.iloc[0]
    need = set(top.values()) | set(ans.ik14[o.mol])
    db = pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles", "mass"],
                       filters=[("ik14", "in", list(need))]).to_pandas()  # fmt: skip
    db = db.drop_duplicates("ik14").set_index("ik14")
    lib = SpectralLibrary("artifacts/library", EXTRA)
    st = load_structures("artifacts/library", EXTRA).drop_duplicates("ik14")
    smiles_of = dict(zip(st.ik14, st.smiles, strict=True))
    mask = np.ones(len(lib.meta), bool)
    qr = np.array(open("artifacts/np_h/query_rows.txt").read().split(), dtype=np.int64)
    mask[qr[qr < len(mask)]] = False
    idx = AnalogIndex("artifacts/analog_ext", AnalogConfig(exact_top_rows=300))
    t = pd.read_parquet("artifacts/np_h/test.parquet")

    def mass_of(*iks):
        return float(next(db.mass[k] for k in iks if k in db.index))

    cfg = io.PreprocessConfig()
    rows = []
    for _, r in o.iterrows():
        m, a_ik, t_ik = r.mol, ans.ik14[r.mol], top[r.mol]
        q = t[t.molecule_id == m]
        spec = io.preprocess_frame(q, cfg)
        idx.set_mask(mask)
        allan = idx.analogs(spec, q.precursor_mz.tolist(), q.ionization_mode.astype(str).tolist(),
                            mass_of(a_ik, t_ik), lib=lib)  # fmt: skip
        an = allan.drop([a_ik, t_ik], errors="ignore")
        an = an[[k in smiles_of for k in an.index]]
        sm = [ans.smiles[m], db.smiles.get(t_ik, smiles_of.get(t_ik))]
        if sm[1] is None:
            print(m, "our #1 has no SMILES; skipped", flush=True)
            continue
        v, t1, tm = vote_features(sm, an, [smiles_of[k] for k in an.index])
        rows.append({"mol": m, "stratum": r.stratum, "pub_rank_our1": r.fin_ourtop,
                     "n_analogs": len(an), "best_analog_sim": an.iloc[0] if len(an) else 0.0,
                     "vote_ans": v[0], "vote_our1": v[1], "top1_ans": t1[0], "top1_our1": t1[1],
                     "max_ans": tm[0], "max_our1": tm[1],
                     "self_ans": allan.get(a_ik, 0.0),
                     "self_our1": allan.get(t_ik, 0.0)})  # fmt: skip
        print(m, len(an), f"vote ans {v[0]:.2f} our1 {v[1]:.2f}", flush=True)
    x = pd.DataFrame(rows)
    x.to_csv("build/top6_analogs.csv", index=False)
    x["dropped"] = x.pub_rank_our1.isna()
    print("\nMorgan-2 Tanimoto to the query's analogs (higher = more alike); answer vs our #1")
    for name, g in (("all", x), ("our #1 absent from public list", x[x.dropped]),
                    ("our #1 kept in public list", x[~x.dropped])):  # fmt: skip
        print(f"{name} (n={len(g)}): vote ans>our1 {(g.vote_ans > g.vote_our1).sum()}, "
              f"top-analog ans>our1 {(g.top1_ans > g.top1_our1).sum()}, "
              f"median vote {g.vote_ans.median():.2f} vs {g.vote_our1.median():.2f}, "
              f"median best analog sim {g.best_analog_sim.median():.2f}; "
              f"own refs (self sim>0) ans {(g.self_ans > 0).sum()} our1 {(g.self_our1 > 0).sum()}")


if __name__ == "__main__":
    main()
