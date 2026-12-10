"""L7 feasibility (9 Dec): can Learned Physics (w256) supply Tally's piece prior?

1. Ties: in Tally-L4's losses where truth and rival explain the same intensity by mass
   (truth-only <= 2 %, from build/frag_indistinguishable.parquet), does LP's own score (the
   cached 'phys' of the 026r window) prefer the truth? (If not, an LP prior cannot fix them.)
2. Alignment: for a sample of molecules, the share of Tally pieces (compositions, sheet3) that
   LP's fragment table (casmi.physics frag_table) also has, and LP's coverage (<= 60 heavy atoms).
3. Per-piece separation: on tied losses, LP's predicted share (at the spectrum's energy) of the
   pieces that explain observed peaks, truth vs rival.

    python scripts/l7_feasibility.py [--n 150]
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
from frag_measurements import match, ph  # noqa: E402

from casmi import chem  # noqa: E402
from casmi.bondtable import BarrierTable, energy_per_dof  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.learned_physics import curve_spectrum  # noqa: E402
from casmi.models.fragapp import load_curve_net  # noqa: E402
from casmi.physics import PhysicsScorer  # noqa: E402
from casmi.sheets import M_H_ATOM, sheet3  # noqa: E402

RDLogger.DisableLog("rdApp.*")
P1 = "artifacts/models/physics_v1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    t0 = time.time()
    d = pd.read_parquet("build/frag_indistinguishable.parquet")
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet", columns=["qid", "ik14", "phys"]).drop_duplicates(["qid", "ik14"])
    phys = dict(zip(zip(w.qid, w.ik14), w.phys))
    d["phys_truth"] = [phys.get((q, t), np.nan) for q, t in zip(d.qid, d.truth)]
    d["phys_rival"] = [phys.get((q, r), np.nan) for q, r in zip(d.qid, d.rival)]
    L = d[d.lost]
    print("== 1  does LP prefer the truth where Tally loses? (cached LP score of the 026r window)")
    for name, s in (("all Tally losses", L), ("tied (truth-only <= 2 %)", L[L.truth_only <= 0.02]),
                    ("mutual ties (both <= 2 %)", L[(L.truth_only <= 0.02) & (L.rival_only <= 0.02)]),
                    ("fixable (truth-only > 5 %)", L[L.truth_only > 0.05])):
        ok = s[np.isfinite(s.phys_truth) & np.isfinite(s.phys_rival)]
        print(f"  {name:28s} n {len(s):3d}, LP-scored both {len(ok):3d}: LP prefers truth in "
              f"{(ok.phys_truth > ok.phys_rival).mean():.1%}" if len(ok) else f"  {name}: no LP scores")
    W = d[~d.lost]
    ok = W[np.isfinite(W.phys_truth) & np.isfinite(W.phys_rival)]
    print(f"  (control: Tally's wins, n {len(ok)}: LP prefers truth in {(ok.phys_truth > ok.phys_rival).mean():.1%})")

    # 2 + 3 on a sample of tied losses
    tied = L[(L.truth_only <= 0.02)].sample(min(a.n, int((L.truth_only <= 0.02).sum())), random_state=0)
    need = sorted(set(tied.truth) | set(tied.rival))
    smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                             filters=[("ik14", "in", need)]).to_pandas().itertuples(index=False))  # fmt: skip
    sc = PhysicsScorer(f"{P1}/bond_barriers", f"{P1}/bond_table_x.parquet", variants=f"{P1}/variants.json")
    net = load_curve_net("artifacts/models/learned_physics_w256/model.pt")
    bar = BarrierTable(f"{P1}/bond_barriers")
    lib = SpectralLibrary("artifacts/library")
    qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")
    align, sep = [], []
    for i, r in enumerate(tied.itertuples()):
        per = {}
        for which, ik in (("truth", r.truth), ("rival", r.rival)):
            s = smi.get(ik, "")
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            sh = sheet3(m, bar)
            t = sc.table(s) if m.GetNumAtoms() <= 60 else None
            if sh is None:
                continue
            pm = np.asarray(sh.mass, float)
            if t is None:
                align.append({"which": which, "lp_ok": False, "n_pieces": len(pm)})
                continue
            lp_mass = np.asarray(t.mass, float)  # LP fragment neutral masses (as bonded)
            have = match(pm, lp_mass, 5.0)
            align.append({"which": which, "lp_ok": True, "n_pieces": len(pm), "n_lp": len(lp_mass),
                          "pieces_in_lp": float(have.mean())})  # fmt: skip
            per[which] = (s, t, pm)
        if len(per) < 2:
            continue
        rows_ = qr.rows[r.qid]
        ads = qr.adducts[r.qid]
        for row, ad in zip(rows_, ads, strict=True):
            mz, it = lib.spectrum(int(row))
            pmz = float(lib.meta.precursor_mz.iat[int(row)])
            ce = float(lib.meta.collision_energy_ev.iat[int(row)]) if "collision_energy_ev" in lib.meta.columns else np.nan
            keep = mz < pmz - 1.5
            mz, it = mz[keep], it[keep]
            if len(it) == 0:
                continue
            if len(it) > 32:
                top = np.argpartition(-it, 31)[:32]
                mz, it = mz[top], it[top]
            it = it / it.max()
            n = mz - (pmz - chem.neutral_mass(pmz, str(ad)))
            sign = 1.0 if str(ad).endswith("+") else -1.0
            rec = {"qid": r.qid}
            for which, (s, t, pm) in per.items():
                zmz, zwt, prov, _ = curve_spectrum(net, s, t, sign, pmz, energy_per_dof(ce, pmz, t.n_all), provenance=True)
                frag_share = np.bincount(prov[:, 0].astype(int), weights=zwt, minlength=len(t.mass))
                lp_mass = np.asarray(t.mass, float)
                expl = match(lp_mass, n, 20.0) | match(lp_mass + M_H_ATOM, n, 20.0) | match(lp_mass - M_H_ATOM, n, 20.0)
                rec[f"{which}_lp_share_on_peaks"] = float(frag_share[expl].sum() / max(frag_share.sum(), 1e-12))
                rec[f"{which}_n_frag"] = len(t.mass)
            sep.append(rec)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(tied)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    A = pd.DataFrame(align)
    print("\n== 2  alignment: Tally pieces (sheet3 compositions) vs LP fragment table, sampled tied losses")
    print(f"  molecules {len(A)}, LP can score {A.lp_ok.mean():.1%} (<= 60 heavy atoms and a table)")
    ok = A[A.lp_ok]
    if len(ok):
        print(f"  pieces per molecule: Tally median {ok.n_pieces.median():.0f}, LP fragments median {ok.n_lp.median():.0f}; "
              f"share of Tally pieces with an LP fragment of the same mass (5 ppm): median {ok.pieces_in_lp.median():.1%}, mean {ok.pieces_in_lp.mean():.1%}")
    S = pd.DataFrame(sep)
    if len(S):
        S["truth_better"] = S.truth_lp_share_on_peaks > S.rival_lp_share_on_peaks
        print("\n== 3  per-piece separation on tied losses: LP's predicted share of the fragments that explain observed peaks")
        print(f"  spectra {len(S)}: truth {S.truth_lp_share_on_peaks.mean():.3f} vs rival {S.rival_lp_share_on_peaks.mean():.3f}; "
              f"truth higher in {S.truth_better.mean():.1%}")
        g = S.groupby("qid").agg(t=("truth_lp_share_on_peaks", "mean"), r=("rival_lp_share_on_peaks", "mean"))
        print(f"  per query (n {len(g)}): truth higher in {(g.t > g.r).mean():.1%}")
    S.to_parquet("build/l7_feasibility.parquet")
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
