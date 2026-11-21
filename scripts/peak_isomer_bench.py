"""Peak-isomer sub-challenge, benchmark: given a clean peak and its -3..+3 H neighbourhood
(scripts/build_peak_clusters.py), rank the same-formula pieces that could have produced it.

Split by structure (ik14 hash, --test-share). Candidates of a test example: identities with the
same polarity and formula that have >= --min-train training examples (closed set; the share of
test examples whose own identity qualifies is reported as coverage). Isotope peaks are left out
of the features: same formula means the same isotope envelope, so they cannot separate
candidates.

Methods (all fitted on the training structures only):
  chance       expected MRR of a random order
  prior        training frequency of the identity within its formula
  profile      diagonal Gaussian on f = sqrt(v / sum v) per identity, variance pooled per formula
  prior+prof   both (naive Bayes)
  +clean       the same, ignoring H-shift positions where another piece of the molecule also has
               an ion (contam bits)
  +energy      profile means per energy group (CE unknown / low / high), backed off to all

  python scripts/peak_isomer_bench.py [--snapshot artifacts/fragtable]
"""

from __future__ import annotations

import argparse
import glob
import hashlib

import numpy as np
import pandas as pd

KN = ["m3", "m2", "m1", "0", "p1", "p2", "p3"]
PSEUDO = 3.0  # shrinkage of identity means towards the formula mean (pseudo-examples)


def is_test(ik: str, share: float) -> bool:
    return int(hashlib.md5(ik.encode()).hexdigest()[:8], 16) / 2**32 < share


def features(d: pd.DataFrame) -> np.ndarray:
    v = d[[f"v_{k}" for k in KN]].to_numpy(float)
    return np.sqrt(v / np.maximum(v.sum(1, keepdims=True), 1e-12))


def egroup(b: pd.Series) -> np.ndarray:
    return np.where(b == 0, 0, np.where(b <= 2, 1, 2))  # unknown / < 15 meV / >= 15 meV


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def rank_of(scores: np.ndarray, true: int) -> float:
    s = scores
    return 1.0 + (s > s[true]).sum() + 0.5 * (s == s[true]).sum() - 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", default="artifacts/peakiso/clusters")
    ap.add_argument("--test-share", type=float, default=0.2)
    ap.add_argument("--min-train", type=int, default=3)
    ap.add_argument("--snapshot", default="", help="artifacts/fragtable: open-set pool sizes")
    a = ap.parse_args()
    d = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{a.clusters}/part_*.parquet")))
    d = d[d[[f"v_{k}" for k in KN]].sum(1) > 0].reset_index(drop=True)
    d["test"] = [is_test(x, a.test_share) for x in d.ik14]
    d["g"] = d.pol + "|" + d.formula
    d["eg"] = egroup(d.ebin)
    f_all = features(d)
    contam = ((d.contam.to_numpy()[:, None] >> np.arange(7)) & 1).astype(bool)
    tr, te = d[~d.test], d[d.test]
    print(f"{len(d)} clusters from {d.ik14.nunique()} structures; train {len(tr)}, test {len(te)}")
    cnt = tr.groupby(["g", "ident"]).size()
    cand = cnt[cnt >= a.min_train].reset_index(name="n")
    groups = {g: x for g, x in cand.groupby("g") if len(x) >= 2}
    # per-identity means (shrunk to the formula mean) and pooled per-formula variance
    ftr = f_all[~d.test.to_numpy()]
    stats = {}
    for g, x in groups.items():
        m = (tr.g == g).to_numpy()
        fg, ig, eg = ftr[m], tr.ident.to_numpy()[m], tr.eg.to_numpy()[m]
        mu0 = fg.mean(0)
        mus, mus_e = {}, {}
        for ident in x.ident:
            s = ig == ident
            mus[ident] = (fg[s].sum(0) + PSEUDO * mu0) / (s.sum() + PSEUDO)
            for e in range(3):
                se = s & (eg == e)
                mus_e[(ident, e)] = (fg[se].sum(0) + PSEUDO * mus[ident]) / (se.sum() + PSEUDO)
        keep = np.isin(ig, list(x.ident))
        resid = fg[keep] - np.stack([mus[i] for i in ig[keep]])
        var = np.maximum(resid.var(0), 1e-3)
        prior = np.log(x.n.to_numpy() / x.n.sum())
        stats[g] = (list(x.ident), prior, mus, mus_e, var)
    te_idx = np.flatnonzero(d.test.to_numpy())
    rows, n_te, n_cov = [], 0, 0
    for j in te_idx:
        g, ident = d.g.iat[j], d.ident.iat[j]
        n_te += 1
        if g not in stats or ident not in stats[g][0]:
            continue
        n_cov += 1
        ids, prior, mus, mus_e, var = stats[g]
        t = ids.index(ident)
        f, ok, e = f_all[j], ~contam[j], d.eg.iat[j]
        M = np.stack([mus[i] for i in ids])
        ME = np.stack([mus_e[(i, e)] for i in ids])
        ll = -0.5 * (((f - M) ** 2) / var).sum(1)
        ll_c = -0.5 * ((((f - M) ** 2) / var) * ok).sum(1)
        ll_e = -0.5 * ((((f - ME) ** 2) / var) * ok).sum(1)
        n = len(ids)
        rows.append(
            {
                "g": g,
                "n": n,
                "depth": d.depth.iat[j],
                "chance": np.mean(1.0 / np.arange(1, n + 1)),
                "prior": 1 / rank_of(prior, t),
                "profile": 1 / rank_of(ll, t),
                "prior+prof": 1 / rank_of(prior + ll, t),
                "+clean": 1 / rank_of(prior + ll_c, t),
                "+energy": 1 / rank_of(prior + ll_e, t),
                "top1_prior": float(np.argmax(prior) == t),
                "top1_best": float(np.argmax(prior + ll_e) == t),
                "p_top": float(np.max(_softmax(prior + ll_e))),
                "p_true": float(_softmax(prior + ll_e)[t]),
                "p_top_prior": float(np.max(_softmax(prior))),
            }
        )
    r = pd.DataFrame(rows)
    print(
        f"formula groups with >= 2 candidates: {len(groups)}; test examples {n_te}, "
        f"covered {n_cov} ({n_cov / max(n_te, 1):.1%}); candidates median {r.n.median():.0f}"
    )
    m = ["chance", "prior", "profile", "prior+prof", "+clean", "+energy"]
    print("\nMRR (1 = always right)")
    print(r[m + ["top1_prior", "top1_best"]].mean().round(3).to_string())
    r["nb"] = pd.cut(r.n, [1, 2, 4, 8, 1000], labels=["2", "3-4", "5-8", ">8"])
    print("\nby number of candidates")
    print(
        r.groupby("nb", observed=True)[m]
        .mean()
        .round(3)
        .assign(n=r.groupby("nb", observed=True).size())
    )
    print("\nby depth")
    print(r.groupby("depth")[m].mean().round(3).assign(n=r.groupby("depth").size()))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(r), (2000, len(r)))
    for x, y in (("+energy", "prior"), ("+clean", "prior+prof"), ("profile", "chance")):
        dd = (r[x] - r[y]).to_numpy()
        lo, hi = np.percentile(dd[idx].mean(1), [2.5, 97.5])
        print(f"{x} - {y}: {dd.mean():+.3f} ({lo:+.3f} .. {hi:+.3f})")
    # calibration (user, 2026-11-21: "60 % benzene, 40 % cyclohexane" must mean 60 %)
    print("\ncalibration of the top candidate's posterior (prior+profile+energy)")
    r["pb"] = pd.cut(r.p_top, [0, 0.3, 0.5, 0.7, 0.9, 1.0])
    cal = r.groupby("pb", observed=True).agg(
        n=("p_top", "size"), stated=("p_top", "mean"), actual=("top1_best", "mean")
    )
    print(cal.round(3).to_string())
    print(f"mean log P(truth): {np.log(np.maximum(r.p_true, 1e-12)).mean():.3f}")
    if a.snapshot:
        snapshot_pool(a.snapshot, d)


def snapshot_pool(path: str, d: pd.DataFrame) -> None:
    """Open-set pool: same-formula identities in the fragment-table snapshot (seen in >= 3
    structures), for the formulas of the test examples."""
    import duckdb
    from rdkit import Chem, RDLogger

    from casmi.fragtable import piece_formula

    RDLogger.DisableLog("rdApp.*")
    con = duckdb.connect()
    con.execute("SET memory_limit='1500MB'")
    snap = con.execute(
        f"""SELECT any_value(pol) pol, any_value(ident) ident, sum(n_mol) n_mol
            FROM read_parquet('{path}/parts/part_*.parquet') WHERE kind = 'ident'
            GROUP BY key HAVING sum(n_mol) >= 3"""
    ).df()
    form = []
    for s in snap.ident:
        m = Chem.MolFromSmiles(s, sanitize=False)
        form.append(piece_formula(m, range(m.GetNumAtoms())) if m is not None else "")
    snap["g"] = snap.pol + "|" + np.array(form, object)
    pool = snap.groupby("g").size()
    te = d[d.test]
    sizes = pool.reindex(te.g.unique()).fillna(0)
    print(
        f"\nsnapshot: {len(snap)} identities seen in >= 3 structures; same-formula pool per "
        f"test formula: median {sizes.median():.0f}, p90 {sizes.quantile(0.9):.0f}"
    )


if __name__ == "__main__":
    main()
