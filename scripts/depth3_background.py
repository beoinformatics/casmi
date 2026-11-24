"""Depth 3 as a background density, not as fragments (user, 2026-11-24).

Today's likelihood floors every measured peak without a predicted fragment at a share of 1e-3,
the same for every mass and candidate. Here that flat floor becomes candidate-specific:

    p_mix(peak) = (1 - w) * p_LP(peak) + w * b(peak)

p_LP is Learned Physics w256 at depth 2 (the gate's stored peak pairs). b is the normalised
density of the ion masses that the candidate's depth-3-only fragments can reach: one unit
per fragment, spread over the default H-shift prior and isotopes, no physics weights. A
candidate whose depth-3 fragments cover every mass gets a thin b everywhere (no free
explanations); a large peak outside both depth 2 and the depth-3 regions stays at the floor
and counts against the candidate. ``b_int`` is the crude interval version: uniform over the
[min, max] m/z of the depth-3 ions.

    python scripts/depth3_background.py run --workers 3        # top 10 per query, resumable
    python scripts/depth3_background.py report
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.io import low_precision  # noqa: E402
from casmi.physics import DA, LOW, PPM, frag_table, sticks  # noqa: E402

EPS = float(__import__("os").environ.get("D3_EPS", "1e-3"))
OUT = Path("build/depth3_bg.pkl")
_Q = None


def init(queries):
    global _Q
    _Q = pickle.load(open(queries, "rb"))


def background(mz_meas, smz, swt, prec):
    """Per measured peak: share of the background mass within tolerance (summed sticks)."""
    k = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[k], swt[k]
    tot = swt.sum()
    if tot <= 0:
        return np.zeros(len(mz_meas)), np.zeros(len(mz_meas))
    o = np.argsort(smz)
    smz, cw = smz[o], np.concatenate([[0.0], np.cumsum(swt[o])])
    tol = np.maximum(mz_meas * PPM * 1e-6, DA) + 0.005
    lo, hi = np.searchsorted(smz, mz_meas - tol), np.searchsorted(smz, mz_meas + tol, side="right")
    b = (cw[hi] - cw[lo]) / tot
    # interval version: uniform density over [min, max] of the ions, per tolerance window
    c, d = smz[0], smz[-1]
    inside = (mz_meas >= c - tol) & (mz_meas <= d + tol)
    b_int = np.where(inside, 2 * tol / max(d - c, 1.0), 0.0)
    return b, b_int


def one(job):
    qid, top = job
    spectra = [s for s in _Q[qid][0] if len(s[0]) and not low_precision(s[0])]
    out = {}
    for ik, smi in top:
        t = frag_table(smi, 3, max_frag=30000)
        if t is None:
            continue
        w = (t.depth == 3).astype(float)
        per = []
        for mz, it, prec, sign, _ce in spectra:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            ok = (mz >= LOW) & (mz < prec - 0.5)
            mz, it = mz[ok], it[ok]
            mz = mz[it > 0]  # the gate's pairs keep measured peaks > 0, in this order
            if w.sum() == 0:
                per.append((np.zeros(len(mz)), np.zeros(len(mz))))
                continue
            z, v = sticks(t, sign, w)
            per.append(background(mz, z, v, prec))
        out[ik] = {"n3": int(w.sum()), "b": per}
    return qid, out


def run(a):
    g = load_gate(a.gate)
    Q = pickle.load(open(a.queries, "rb"))
    done = pickle.load(open(OUT, "rb")) if OUT.exists() else {}
    jobs = []
    for qid, q in g.groupby("qid"):
        if qid in done or not q.is_answer.any():
            continue
        smi = dict(Q[qid][1])
        top = q.sort_values("curve_ll", ascending=False).ik14.values[: a.k]
        jobs.append((qid, [(ik, smi[ik]) for ik in top]))
    del Q
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.queries,), maxtasksperchild=20) as p:
        for n, (qid, r) in enumerate(p.imap_unordered(one, jobs), 1):
            done[qid] = r
            if n % 25 == 0 or n == len(jobs):
                pickle.dump(done, open(OUT, "wb"))
                print(f"{n}/{len(jobs)} queries, {time.time() - t0:.0f} s", flush=True)


def load_gate(path):
    g = pd.read_parquet(path, columns=["qid", "ik14", "skipped", "curve_ll"])
    g = g[~g.skipped.astype(bool)]
    w = pd.read_parquet("artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"])
    return g.merge(w, on=["qid", "ik14"])


def mix_ll(pairs, bs, w, which):
    """Mean over spectra of sum_i q_i log max((1-w) p_i + w b_i, EPS)."""
    ll = []
    for (o, p), bb in zip(pairs, bs, strict=True):
        m = o > 0
        q = o[m] / o[m].sum()
        pp = p[m] / p.sum() if p.sum() > 0 else np.zeros(m.sum())
        b = bb[0] if which == "density" else bb[1]
        if len(b) != len(q):
            return np.nan
        ll.append((q * np.log(np.maximum((1 - w) * pp + w * b, EPS))).sum())
    return float(np.mean(ll)) if ll else np.nan


def report(a):
    g = load_gate(a.gate)
    bg = pickle.load(open(OUT, "rb"))
    W = [0.0, 0.01, 0.03, 0.1, 0.3]
    rows, miss = [], []
    for qid, r in bg.items():
        q = g[g.qid == qid]
        P = pickle.load(open(f"artifacts/cmp/pairs_w256/{qid}.pkl", "rb"))["pairs"]
        truth = q[q.is_answer].ik14.iloc[0]
        base = q.set_index("ik14").curve_ll
        top = [ik for ik in q.sort_values("curve_ll", ascending=False).ik14.values[: a.k] if ik in r and ik in P]
        if truth not in top:  # truth outside the top 10: re-ranking inside cannot help
            rr = 1 / (1 + (base > base[truth]).sum())  # its place below the top 10 is unchanged
            rows.append({"qid": qid, "split": q.split.iloc[0], "base": rr,
                         **{f"{k}{w}": rr for k in ("d", "i") for w in W}})
            continue
        rec = {"qid": qid, "split": q.split.iloc[0], "base": 1 / (1 + (base > base[truth]).sum())}
        n_above = 0  # candidates outside the top 10 never pass the top 10 (cascade)
        for kind, key in (("density", "d"), ("interval", "i")):
            for w in W:
                s = {ik: mix_ll(P[ik], r[ik]["b"], w, kind) for ik in top}
                s = {k: (v if np.isfinite(v) else -np.inf) for k, v in s.items()}
                rec[f"{key}{w}"] = 1 / (1 + n_above + sum(v > s[truth] for k, v in s.items() if k != truth))
        rows.append(rec)
        # large peaks (> 10 % of the spectrum) the candidate does not predict at depth 2
        best_iso = max((ik for ik in top if ik != truth), key=lambda ik: base[ik], default=None)
        for who, ik in (("truth", truth), ("best isomer", best_iso)):
            if ik is None:
                continue
            for (o, p), bb in zip(P[ik], r[ik]["b"], strict=True):
                m = o > 0
                qq = o[m] / o[m].sum()
                pp = p[m] / p.sum() if p.sum() > 0 else np.zeros(m.sum())
                if len(bb[0]) != len(qq):
                    continue
                big = (qq > 0.10) & (pp < EPS)
                miss.append({"who": who, "split": q.split.iloc[0], "missed_share": qq[big].sum(),
                             "in_d3": qq[big & (bb[0] > 0)].sum(), "n3": r[ik]["n3"]})
    x = pd.DataFrame(rows)
    cols = ["base"] + [f"d{w}" for w in W] + [f"i{w}" for w in W]
    print(f"{len(x)} queries; within-formula MRR, Learned Physics alone (0-1, higher is better)")
    print("base = gate curve_ll (all candidates); dW = density background at weight W, iW = interval")
    print("version (top 10 re-ranked; w 0 = today's score inside the top 10)")
    t = pd.concat([x[cols].mean().rename("all")] + [v[cols].mean().rename(n) for n, v in x.groupby("split")], axis=1)
    print(t.round(3).to_string())
    rng = np.random.default_rng(0)
    for key in ("d", "i"):
        for w in W[1:]:
            dd = (x[f"{key}{w}"] - x[f"{key}0.0"]).values
            bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
            print(f"{key}{w} - {key}0: {dd.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    m = pd.DataFrame(miss)
    print("\nlarge peaks (> 10 %) without a depth-2 prediction, share of spectrum intensity (mean per spectrum)")
    print(m.groupby("who")[["missed_share", "in_d3"]].mean().round(3).to_string())
    print("median depth-3 fragments per candidate:", int(m.n3.median()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--gate", default="build/gate_w256s.parquet")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
