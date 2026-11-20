"""Training-free fragment-count model (meta/plan_formula_density.md, milestone 1b).

Per candidate: enumerate its fragments (casmi.fragment: connected heavy-atom pieces after
<= --depth cleavages, one bridge bond or one ring opened by a same-ring bond pair per step;
the intact molecule dropped). **One fragment, one unit:** a fragment is its heavy-atom set; its
unit is split over its ion variants, H shifts k (m/z = m_f +- m_proton + k m_H, a fixed prior)
times the isotope envelope (M, M+1, M+2 from the fragment's C / H / O / S counts, exact
arithmetic). A lost heavy atom is a different fragment (its own enumeration entry). Predicted
spectrum = sum of the units; peaks at the same mass add up (the "counts").

Scores per spectrum (peaks 50 .. precursor - 0.5; library intensities are sqrt), mean over a
query's spectra:
  share     explained intensity share, presence / absence (classic MetFrag-like reference)
  cos_*     cosine(observed, predicted) with the predicted counts sqrt-transformed like the
            observed intensities; variants: see VARIANTS
Gate: within-formula MRR on np_holdout + nplib_holdout from a diag-window parquet, next to its
two-tower (sim_tt), peak-fragment (sim_pf) and combined (sim) scores. No weights are fitted.

    python scripts/count_model.py artifacts/cmp/peakatom_D.parquet --workers 6
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build_queries  # noqa: E402

from casmi import splits  # noqa: E402
from casmi.bondtable import BarrierTable, BondTable, energy_per_dof  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.formula import M_H, M_PROTON  # noqa: E402
from casmi.fragment import FragmentConfig, enumerate_fragments  # noqa: E402

RDLogger.DisableLog("rdApp.*")
D13C = 1.0033548
KS = np.arange(-3, 4)  # H shifts
# H-shift priors over KS = -3..3 (k = -1: the cut piece itself, k = 0: one H gained)
H_PEAKED = np.array([0.02, 0.08, 0.35, 0.35, 0.12, 0.06, 0.02])
H_FLAT = np.array([0, 1, 1, 1, 1, 1, 0], float)
# name: (max depth, H prior, isotopes, per-depth weights)
VARIANTS = {
    "cos": (2, H_PEAKED, True, (1.0, 1.0)),
    "cos_noiso": (2, H_PEAKED, False, (1.0, 1.0)),
    "cos_flatH": (2, H_FLAT, True, (1.0, 1.0)),
    "cos_d1": (1, H_PEAKED, True, (1.0, 0.0)),
    "cos_d1x3": (2, H_PEAKED, True, (3.0, 1.0)),
}
# with --bond-table: fragment weight = prod over boundary bonds p_b ("bond"), times
# prod over internal bonds (1 - p_b) ("surv": the fragment must not break further)
BOND_VARIANTS = {
    "cos_bond": (2, H_PEAKED, True, "bond"),
    "cos_bond_d1": (1, H_PEAKED, True, "bond"),
    "cos_surv": (2, H_PEAKED, True, "surv"),
}
# with --barriers: the same, p_b at the spectrum's energy per mode (pooled table if CE unknown)
BARRIER_VARIANTS = {
    "cos_barrier": (2, H_PEAKED, True, "bond"),
    "cos_barrier_d1": (1, H_PEAKED, True, "bond"),
}
_BT: BondTable | None = None
_BAR: BarrierTable | None = None
PPM, DA, LOW, BIN = 10.0, 0.003, 50.0, 0.005


def frag_table(smiles: str, depth: int, max_frag: int):
    """(mass, depth, nC, nH, nO, nS, w_bond, w_surv) of every fragment except the intact
    molecule, or None; the bond weights are 1 without a bond table."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    fr = enumerate_fragments(m, FragmentConfig(max_depth=depth, max_fragments=max_frag))
    if fr is None:
        return None
    sym = np.array([a.GetSymbol() for a in m.GetAtoms()])
    nh = np.array([a.GetTotalNumHs() for a in m.GetAtoms()])
    keep = fr.depth > 0
    idx = [np.fromiter(a, int) for a, k in zip(fr.atoms, keep, strict=True) if k]
    cnt = lambda e: np.array([(sym[i] == e).sum() for i in idx])  # noqa: E731
    wb = ws = np.ones(len(idx))
    bm = None
    if _BT is not None and m.GetNumBonds():
        inside = np.zeros((len(idx), m.GetNumAtoms()), bool)
        for r, i in enumerate(idx):
            inside[r, i] = True
        u = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()])
        v = np.array([b.GetEndAtomIdx() for b in m.GetBonds()])
        p = np.clip(_BT.bond_p(m), 1e-4, 1 - 1e-4)
        bm = (inside[:, u] ^ inside[:, v]).astype(float)
        wb = np.exp(bm @ np.log(p))
        ws = wb * np.exp((inside[:, u] & inside[:, v]) @ np.log1p(-p))
    return (
        fr.masses[keep],
        fr.depth[keep],
        cnt("C"),
        np.array([nh[i].sum() for i in idx]),
        cnt("O"),
        cnt("S"),
        wb,
        ws,
        bm,
        m,
    )


def sticks(t, sign: float, hprior, iso: bool, dw):
    """Predicted ion sticks (m/z, weight) for one fragment table; each fragment sums to its
    depth weight."""
    mass, depth, nc, nh, no, ns, wb, ws = t[:8]
    if dw == "bond":
        w = wb
    elif dw == "surv":
        w = ws
    else:
        w = np.where(depth == 1, dw[0], dw[1]).astype(float)
    hp = hprior / hprior.sum()
    if iso:
        r1 = 0.0107 * nc + 0.000115 * nh + 0.00038 * no + 0.0079 * ns
        r2 = r1**2 / 2 + 0.00205 * no + 0.0442 * ns
        env = np.stack([np.ones_like(r1), r1, r2], 1)
        env /= env.sum(1, keepdims=True)
        dm = np.array([0.0, D13C, 2 * D13C])
    else:
        env, dm = np.ones((len(mass), 1)), np.zeros(1)
    mz = mass[:, None, None] + sign * M_PROTON + KS[None, :, None] * M_H + dm[None, None, :]
    wt = w[:, None, None] * hp[None, :, None] * env[:, None, :]
    ok = wt > 0
    return mz[ok], wt[ok]


def cos_score(mz, it, smz, swt, prec):
    """cosine(observed sqrt intensities, sqrt of predicted counts), both on LOW .. prec - 0.5;
    observed-side counts within tolerance, predicted norm on a BIN grid."""
    keep = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[keep], swt[keep]
    if not len(smz) or not len(mz):
        return 0.0
    o = np.argsort(smz)
    smz, cw = smz[o], np.concatenate([[0.0], np.cumsum(swt[o])])
    tol = np.maximum(mz * PPM * 1e-6, DA)
    lo, hi = np.searchsorted(smz, mz - tol), np.searchsorted(smz, mz + tol, side="right")
    at = np.sqrt(np.maximum(cw[hi] - cw[lo], 0))
    b = np.bincount(np.floor((smz - LOW) / BIN).astype(np.int64), weights=swt[o])
    norm = np.sqrt(b.sum())  # norm of the sqrt-count vector
    return float((it * at).sum() / (np.linalg.norm(it) * norm + 1e-12))


def _init(bond_table, barriers=""):
    global _BT, _BAR, VARIANTS
    if bond_table:
        _BT = BondTable(bond_table)
        VARIANTS = {**VARIANTS, **BOND_VARIANTS}
    if barriers:
        _BAR = BarrierTable(barriers)
        VARIANTS = {**VARIANTS, **BARRIER_VARIANTS}


def at_energy(t, ce: float, prec: float):
    """Fragment table with boundary-bond weights at this spectrum's energy per mode."""
    if t is None or _BAR is None or t[8] is None:
        return t
    m = t[9]
    n_all = m.GetNumAtoms() + sum(a.GetTotalNumHs() for a in m.GetAtoms())
    x = energy_per_dof(ce, prec, n_all)
    if not np.isfinite(x):
        return t
    p = np.clip(_BAR.bond_p(m, x), 1e-4, 1 - 1e-4)
    w = np.exp(t[8] @ np.log(p))
    return (*t[:6], w, w, *t[8:])


def score_query(job):
    qid, cands, spectra, max_frag = job
    rows = []
    for ik, smi in cands:
        res = {"qid": qid, "ik14": ik}
        tabs = {d: frag_table(smi, d, max_frag) for d in (1, 2)}
        if tabs[2] is None:
            rows.append(res)
            continue
        acc = {k: [] for k in ["share", *VARIANTS]}
        for mz, it, prec, sign, ce in spectra:
            keep = (mz >= LOW) & (mz < prec - 0.5)
            mz, it = mz[keep], it[keep]
            if not len(mz) or it.sum() <= 0:
                continue
            tx = {d: at_energy(tabs[d], ce, prec) for d in (1, 2)}
            for name, (d, hp, iso, dw) in VARIANTS.items():
                tb = tx[d] if name in BARRIER_VARIANTS else tabs[d]
                smz, swt = sticks(tb, sign, hp, iso, dw)
                acc[name].append(cos_score(mz, it, smz, swt, prec))
            smz, _ = sticks(tabs[2], sign, H_FLAT, False, (1.0, 1.0))
            smz = np.sort(smz)
            tol = np.maximum(mz * PPM * 1e-6, DA)
            hit = np.searchsorted(smz, mz + tol, side="right") > np.searchsorted(smz, mz - tol)
            i2 = it**2
            acc["share"].append(float((i2 * hit).sum() / i2.sum()))
        res.update({k: float(np.mean(v)) if v else np.nan for k, v in acc.items()})
        res["n_frag"] = len(tabs[2][0])
        rows.append(res)
    return rows


def rr(s: np.ndarray, a: np.ndarray) -> float:
    s = np.nan_to_num(s, nan=-np.inf)
    return 1.0 / (1 + int((s > s[a].max()).sum()))


def report(w: pd.DataFrame, cols) -> None:
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731
    combos = [c for c in ("cos", "share", "cos_bond", "cos_barrier") if c in w]
    for c in combos:
        w[f"sim+{c}"] = w.groupby("qid").sim.transform(z) + w.groupby("qid")[c].transform(z)
    cols = [*cols, *[f"sim+{c}" for c in combos]]
    out = []
    for (sp, _q), g in w.groupby(["split", "qid"]):
        a = g.is_answer.to_numpy()
        if a.any():
            out.append(
                {
                    "split": sp,
                    "cho": "N" not in g.formula.iloc[0],
                    "n": len(g),
                    **{c: rr(g[c].to_numpy(float), a) for c in cols},
                }
            )
    r = pd.DataFrame(out)
    print(f"within-formula MRR ({len(r)} queries; candidates median {r.n.median():.0f})")
    t = r.groupby("split")[cols].mean().T
    t2 = r[r.cho].groupby("split")[cols].mean().T.add_suffix(" CHO")
    t3 = r[r.n > 1].groupby("split")[cols].mean().T.add_suffix(" n>1")
    print(pd.concat([t, t2, t3], axis=1).round(3).to_string())
    print("random (1/n mean):", r.groupby("split").n.apply(lambda n: (1 / n).mean()).round(3))
    rng = np.random.default_rng(0)
    for sp, g in r.groupby("split"):
        for c in ("cos", "sim+cos"):
            ref = "sim_tt" if c == "cos" else "sim"
            d = (g[c] - g[ref]).to_numpy()
            bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            print(
                f"  {sp:14s} {c} - {ref}: {d.mean():+.3f} "
                f"({np.percentile(bs, 2.5):+.3f} .. {np.percentile(bs, 97.5):+.3f})"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("windows")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-frag", type=int, default=6000)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/count_model.parquet")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--bond-table", default="")
    ap.add_argument("--barriers", default="")
    ap.add_argument("--ce-cache", default="artifacts/ce_inst_cache.parquet")
    args = ap.parse_args()

    cols = ["qid", "split", "ik14", "formula", "sim", "sim_tt", "sim_pf", "is_answer"]
    w = pd.read_parquet(args.windows, columns=cols)
    af = w[w.is_answer].groupby("qid").formula.first()
    w = w[w.formula == w.qid.map(af)].drop_duplicates(["qid", "ik14"])
    qids = list(af.index)
    if args.max_queries:
        qids = qids[: args.max_queries]
        w = w[w.qid.isin(qids)]
    part = Path(args.out).with_suffix(".partial.parquet")
    done = pd.read_parquet(part) if part.exists() else pd.DataFrame(columns=["qid"])
    todo = [q for q in qids if q not in set(done.qid)]
    print(f"{len(qids)} queries, {len(w)} candidates; {len(todo)} to score", flush=True)

    if todo:
        db = pq.read_table(args.db, columns=["ik14", "smiles"]).to_pandas()
        smi_of = db.drop_duplicates("ik14").set_index("ik14").smiles
        del db
        rows = splits.load_rows("data/raw/train.parquet", "artifacts/train_ik14.parquet")
        sd = Path("artifacts/splits")
        queries = {
            q.qid: q
            for q in build_queries(
                rows,
                pd.read_parquet(sd / "row_assign.parquet"),
                pd.read_parquet(sd / "structures.parquet"),
            )
            if q.qid in set(todo)
        }
        del rows
        lib = SpectralLibrary("artifacts/library")
        ce_of = pd.read_parquet(args.ce_cache, columns=["ce"]).ce.to_numpy(float)
        jobs = []
        for qid in todo:
            q = queries[qid]
            spectra = []
            for r, p, a in zip(q.rows, q.precursor_mz, q.adducts, strict=True):
                mz, it = lib.spectrum(r)
                spectra.append(
                    (
                        np.asarray(mz, float),
                        np.asarray(it, float),
                        p,
                        1.0 if a.endswith("+") else -1.0,
                        ce_of[r],
                    )
                )
            g = w[w.qid == qid]
            jobs.append((qid, [(ik, smi_of[ik]) for ik in g.ik14], spectra, args.max_frag))
        del lib, queries
        acc, t0 = [done], time.time()
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        with Pool(
            args.workers, initializer=_init, initargs=(args.bond_table, args.barriers)
        ) as pool:
            for i, res in enumerate(pool.imap_unordered(score_query, jobs), 1):
                acc.append(pd.DataFrame(res))
                if i % 25 == 0 or i == len(jobs):
                    pd.concat(acc, ignore_index=True).to_parquet(part, index=False)
                    print(f"  {i}/{len(jobs)} queries, {time.time() - t0:.0f}s", flush=True)
        done = pd.concat(acc, ignore_index=True)
    s = done.drop_duplicates(["qid", "ik14"])
    w = w.merge(s, on=["qid", "ik14"], how="left")
    w.to_parquet(args.out, index=False)
    _init(args.bond_table, args.barriers)
    report(w, ["sim_tt", "sim_pf", "sim", "share", *VARIANTS])


if __name__ == "__main__":
    main()
