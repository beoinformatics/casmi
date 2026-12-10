"""Fragmentation measurement batch (9 Dec, after scripts/explained_intensity.py): what in the
spectrum representation is worth changing. Same queries, spectra, decoys and tolerance logic as
explained_intensity.py (gate queries, top-32 peaks, decoy = another answer of the closest mass and
a different formula; "excess" = true - decoy = signal above chance).

  A  tolerance: cumulative explained intensity at 5 / 10 / 20 ppm
  B  per-loss precision: among intensity the pieces (+-H) leave unexplained, the share each
     neutral loss matches (true vs decoy)
  C  +-H range: intensity matched by piece + k H for k = -4..+5 (first match by |k|)
  D  isotopes: among peaks nothing explains, the share sitting 1.00336 Da above an explained peak
  E  two-loss chains: residual after single losses matched by piece - L1 - L2
  F  discriminative share: of the intensity the true molecule's pieces (+-H) explain, how much
     is also explained by its same-formula rivals in the Dcut window (top 6 by Dcut)
  G  rescore depth: the answer's final rank in the 026r pipeline (cache rk_026r_qinfo)
  H  retrieval window: answer recall and candidate counts for several ppm windows

    python scripts/frag_measurements.py [--limit N]
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

sys.path.insert(0, "scripts")
from explained_intensity import subformula_masses  # noqa: E402

from casmi import chem  # noqa: E402
from casmi.bondtable import BarrierTable  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.models.sheetnet2 import NEUTRAL_LOSSES  # noqa: E402
from casmi.sheets import M_H_ATOM, sheet3  # noqa: E402

RDLogger.DisableLog("rdApp.*")
C13 = 1.0033548
CHAIN_LOSSES = ["H2O", "NH3", "CO", "CO2", "CH2O2", "C6H10O5", "C5H8O4", "C6H10O4"]


def tol(m, ppm=20.0):
    return np.maximum(m * ppm * 1e-6, 0.003 * ppm / 20.0)


def match(n, targets, ppm=20.0):
    if len(targets) == 0:
        return np.zeros(len(n), bool)
    t = np.sort(np.asarray(targets, float))
    i = np.searchsorted(t, n)
    lo, hi = t[np.clip(i - 1, 0, len(t) - 1)], t[np.clip(i, 0, len(t) - 1)]
    return (np.abs(n - lo) <= tol(n, ppm)) | (np.abs(n - hi) <= tol(n, ppm))


def ph(pieces, ks):
    return np.concatenate([pieces + k * M_H_ATOM for k in ks])


def loss_targets(pieces, names, ks=(-1, 0, 1)):
    L = np.array([NEUTRAL_LOSSES[n] for n in names])
    return np.concatenate([(pieces[:, None] - L[None, :] + k * M_H_ATOM).ravel() for k in ks])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rivals", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet",
                        columns=["qid", "split", "ik14", "formula", "sim1", "is_answer"])  # fmt: skip
    ans = w[w.is_answer].drop_duplicates("qid").set_index("qid")
    qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")
    qids = [q for q in ans.index if q in qr.index][: a.limit or None]
    rivals = {}
    for q in qids:
        g = w[(w.qid == q) & (~w.is_answer) & (w.formula == ans.formula[q])].sort_values("sim1", ascending=False)
        rivals[q] = list(g.ik14[: a.rivals])
    need = sorted(set(ans.ik14) | {k for v in rivals.values() for k in v})
    smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                             filters=[("ik14", "in", need)]).to_pandas().itertuples(index=False))  # fmt: skip
    lib = SpectralLibrary("artifacts/library")
    bar = BarrierTable("artifacts/models/physics_v1/bond_barriers")
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mols = {q: Chem.MolFromSmiles(smi.get(ans.ik14[q], "")) for q in qids}
    mols = {q: m for q, m in mols.items() if m is not None}
    mass = {q: ExactMolWt(m) for q, m in mols.items()}
    form = {q: CalcMolFormula(m) for q, m in mols.items()}
    cache: dict = {}

    def pieces_of(key, smiles):
        if key not in cache:
            m = Chem.MolFromSmiles(smiles)
            sh = sheet3(m, bar) if m is not None else None
            cache[key] = None if sh is None else np.asarray(sh.mass, float)
        return cache[key]

    print(f"queries {len(mols)}; loading done {time.time() - t0:.0f}s", flush=True)
    rows_A, rows_B, rows_C, rows_D, rows_E, rows_F = [], [], [], [], [], []
    for i, q in enumerate(mols):
        others = [o for o in mols if o != q and form[o] != form[q]]
        decoy = min(others, key=lambda o: abs(mass[o] - mass[q]))
        P = {"true": pieces_of(ans.ik14[q], smi[ans.ik14[q]]), "decoy": pieces_of(ans.ik14[decoy], smi[ans.ik14[decoy]])}
        if P["true"] is None or P["decoy"] is None:
            continue
        S = {"true": subformula_masses(mols[q]), "decoy": subformula_masses(mols[decoy])}
        riv = [pieces_of(k, smi[k]) for k in rivals[q] if k in smi]
        riv = [r for r in riv if r is not None]
        for row, ad in zip(qr.rows[q], qr.adducts[q], strict=True):
            mz, it = lib.spectrum(int(row))
            pmz = float(lib.meta.precursor_mz.iat[int(row)])
            keep = mz < pmz - 1.5
            mz, it = mz[keep], it[keep]
            if len(it) == 0:
                continue
            if len(it) > 32:
                top = np.argpartition(-it, 31)[:32]
                mz, it = mz[top], it[top]
            it = it / it.max()
            n = mz - (pmz - chem.neutral_mass(pmz, str(ad)))
            tot = it.sum()
            base = {"qid": q, "split": ans.split[q], "row": int(row)}
            for which in ("true", "decoy"):
                p, sf = P[which], S[which]
                # A: cumulative at several tolerances
                for ppm in (5.0, 10.0, 20.0):
                    m1 = match(n, p, ppm)
                    m2 = m1 | match(n, ph(p, (-1, 1, 2, 3)), ppm) | match(n, p - 2 * M_H_ATOM, ppm)
                    m3 = m2 | match(n, loss_targets(p, list(NEUTRAL_LOSSES)), ppm)
                    m4 = m3 | match(n, sf, ppm)
                    rows_A.append({**base, "which": which, "ppm": ppm, "pieces": it[m1].sum() / tot,
                                   "pieces_H": it[m2].sum() / tot, "losses": it[m3].sum() / tot,
                                   "subformula": it[m4].sum() / tot})  # fmt: skip
                # residual after pieces +-H at 20 ppm
                mH = match(n, p) | match(n, ph(p, (-1, 1, 2, 3))) | match(n, p - 2 * M_H_ATOM)
                R = ~mH
                rint = it[R].sum()
                # B: per-loss share of the residual intensity
                rec = {**base, "which": which, "residual": rint / tot}
                for name in NEUTRAL_LOSSES:
                    rec[name] = it[R & match(n, loss_targets(p, [name]))].sum() / tot
                rows_B.append(rec)
                # C: +-H range, first match by |k| then sign
                done = np.zeros(len(n), bool)
                rec = {**base, "which": which}
                for k in sorted(range(-4, 6), key=lambda k: (abs(k), k)):
                    hit = match(n, p + k * M_H_ATOM) & ~done
                    rec[f"k{k:+d}"] = it[hit].sum() / tot
                    done |= hit
                rows_C.append(rec)
                # D: isotopes among the unexplained
                mL = mH | match(n, loss_targets(p, list(NEUTRAL_LOSSES)))
                unexpl = ~mL
                iso = unexpl & match(n, n[mL] + C13)
                rows_D.append({**base, "which": which, "unexplained": it[unexpl].sum() / tot,
                               "isotope_of_explained": it[iso].sum() / tot})  # fmt: skip
                # E: two-loss chains on the residual after single losses
                L = np.array([NEUTRAL_LOSSES[x] for x in CHAIN_LOSSES])
                pair = (L[:, None] + L[None, :]).ravel()
                chain = np.concatenate([(p[:, None] - pair[None, :] + k * M_H_ATOM).ravel() for k in (-1, 0, 1)])
                rows_E.append({**base, "which": which, "residual": it[~mL].sum() / tot,
                               "chain": it[~mL & match(n, chain)].sum() / tot})  # fmt: skip
            # F: discriminative share (true molecule vs its same-formula rivals)
            if len(riv) >= 3:
                p = P["true"]
                mH = match(n, p) | match(n, ph(p, (-1, 1, 2, 3))) | match(n, p - 2 * M_H_ATOM)
                cnt = np.zeros(len(n), int)
                for r in riv:
                    cnt += (match(n, r) | match(n, ph(r, (-1, 1, 2, 3))) | match(n, r - 2 * M_H_ATOM)).astype(int)
                ex = it[mH].sum()
                top5 = np.argsort(-it)[:5]
                rows_F.append({**base, "n_rivals": len(riv), "explained": ex / tot,
                               "unique": it[mH & (cnt == 0)].sum() / max(ex, 1e-9),
                               "minority": it[mH & (cnt > 0) & (cnt < len(riv) / 2)].sum() / max(ex, 1e-9),
                               "shared": it[mH & (cnt >= len(riv) / 2)].sum() / max(ex, 1e-9),
                               "top5_explained": mH[top5].mean(), "top5_unique": (mH[top5] & (cnt[top5] == 0)).mean(),
                               "top5_shared": (mH[top5] & (cnt[top5] >= len(riv) / 2)).mean()})  # fmt: skip
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(mols)} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    A, B, C, D, E, F = (pd.DataFrame(x) for x in (rows_A, rows_B, rows_C, rows_D, rows_E, rows_F))
    for name, d in (("A", A), ("B", B), ("C", C), ("D", D), ("E", E), ("F", F)):
        d.to_parquet(f"build/frag_meas_{name}.parquet")
    pct = lambda x: (x * 100).round(1)  # noqa: E731

    def by_split(d, cols):
        out = []
        for split in [*sorted(d.split.unique()), "all"]:
            s = d if split == "all" else d[d.split == split]
            g = s.groupby("which")[cols].mean()
            out.append(pd.Series(g.loc["true"], name=(split, "true")))
            out.append(pd.Series(g.loc["decoy"], name=(split, "decoy")))
            out.append(pd.Series(g.loc["true"] - g.loc["decoy"], name=(split, "excess")))
        return pct(pd.DataFrame(out))

    print("\n== A  cumulative explained intensity (%) by tolerance; true / decoy / excess")
    for ppm in (5.0, 10.0, 20.0):
        print(f"-- {ppm:.0f} ppm")
        print(by_split(A[A.ppm == ppm], ["pieces", "pieces_H", "losses", "subformula"]).to_string())
    print("\n== B  per-loss share of total intensity among the residual after pieces +-H (20 ppm); excess = signal")
    print(by_split(B, ["residual", *NEUTRAL_LOSSES]).to_string())
    print("\n== C  intensity (%) matched by piece + k H, first match by |k| (20 ppm)")
    print(by_split(C, [c for c in C.columns if c.startswith("k")]).to_string())
    print("\n== D  unexplained intensity (%) and the part that is a 13C isotope of an explained peak")
    print(by_split(D, ["unexplained", "isotope_of_explained"]).to_string())
    print("\n== E  residual after single losses (%) and the part matched by two-loss chains")
    print(by_split(E, ["residual", "chain"]).to_string())
    print("\n== F  of the intensity the true molecule's pieces +-H explain: share explained by 0 rivals (unique), "
          "< half (minority), >= half (shared); and the top-5 peaks (fraction of 5); per split")
    cols = ["explained", "unique", "minority", "shared", "top5_explained", "top5_unique", "top5_shared"]
    g = F.groupby("split")[cols].mean()
    g.loc["all"] = F[cols].mean()
    print(pct(g).to_string(), f"\n(queries with >= 3 same-formula rivals: {F.qid.nunique()})")
    # G: rescore depth
    qi = pd.read_parquet("artifacts/cache/rk_026r_qinfo.parquet")
    print("\n== G  answer's final rank in the 026r pipeline (cache, c1 queries): share beyond rank 25 / 64 / not found")
    g = qi.groupby("split").apply(lambda s: pd.Series({"n": len(s), "rank>25": (s["rank"] > 25).mean(),
                                                        "rank>64": (s["rank"] > 64).mean(),
                                                        "not_found": s["rank"].isna().mean(),
                                                        "median_rank": s["rank"].median()}))
    print(g.round(3).to_string())
    # H: retrieval window
    try:
        from casmi.candidates.db import CandidateDB

        db = CandidateDB("artifacts/db/candidates.parquet")
        recs = []
        for q in mols:
            row, ad = int(qr.rows[q][0]), str(qr.adducts[q][0])
            pmz = float(lib.meta.precursor_mz.iat[row])
            m0 = chem.neutral_mass(pmz, ad)
            for label, lo, hi in (("±5", -5, 5), ("±10 (current)", -10, 10), ("±15", -15, 15),
                                  ("+1.9 ±5", -3.1, 6.9), ("+1.9 ±7", -5.1, 8.9), ("+1.9 ±10", -8.1, 11.9)):
                c = db.query(m0, lo_ppm=lo, hi_ppm=hi)
                recs.append({"split": ans.split[q], "window": label, "n_cand": len(c),
                             "recall": float(ans.ik14[q] in set(c.ik14))})  # fmt: skip
        H = pd.DataFrame(recs)
        H.to_parquet("build/frag_meas_H.parquet")
        print("\n== H  retrieval window (ppm on the neutral mass): answer recall and median candidate count, per split")
        print(H.groupby(["split", "window"]).agg(recall=("recall", "mean"), median_cands=("n_cand", "median"),
                                                 p90_cands=("n_cand", lambda x: x.quantile(0.9))).round(3).to_string())  # fmt: skip
    except Exception as e:  # the DB is optional here
        print(f"\n== H  skipped: {type(e).__name__}: {str(e)[:200]}")
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
