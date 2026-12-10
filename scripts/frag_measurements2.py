"""Follow-ups to frag_measurements.py (9 Dec):
  A2  internal calibration: shift each spectrum's peaks by the precursor's own ppm error against
      the candidate's theoretical mass (known for every candidate at inference), then cumulative
      explained intensity at 5 / 10 / 20 ppm, true vs decoy.
  F2  where the discriminative peaks sit: intensity quantile (0 weakest .. 1 base peak) and
      relative height of peaks explained by the true molecule but by few / no same-formula rivals,
      vs peaks shared by most rivals.
"""
import sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
sys.path.insert(0, "scripts")
from frag_measurements import match, ph, loss_targets
from casmi import chem
from casmi.bondtable import BarrierTable
from casmi.candidates.library import SpectralLibrary
from casmi.models.sheetnet2 import NEUTRAL_LOSSES
from casmi.sheets import M_H_ATOM, sheet3
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog("rdApp.*")
t0 = time.time()
w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet", columns=["qid", "split", "ik14", "formula", "sim1", "is_answer"])
ans = w[w.is_answer].drop_duplicates("qid").set_index("qid")
qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")
qids = [q for q in ans.index if q in qr.index]
rivals = {q: list(w[(w.qid == q) & (~w.is_answer) & (w.formula == ans.formula[q])].sort_values("sim1", ascending=False).ik14[:6]) for q in qids}
need = sorted(set(ans.ik14) | {k for v in rivals.values() for k in v})
smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"], filters=[("ik14", "in", need)]).to_pandas().itertuples(index=False))
lib = SpectralLibrary("artifacts/library"); bar = BarrierTable("artifacts/models/physics_v1/bond_barriers")
mols = {q: Chem.MolFromSmiles(smi.get(ans.ik14[q], "")) for q in qids}; mols = {q: m for q, m in mols.items() if m is not None}
mass = {q: ExactMolWt(m) for q, m in mols.items()}; form = {q: CalcMolFormula(m) for q, m in mols.items()}
cache = {}
def pieces_of(k):
    if k not in cache:
        m = Chem.MolFromSmiles(smi.get(k, "")); sh = sheet3(m, bar) if m is not None else None
        cache[k] = None if sh is None else np.asarray(sh.mass, float)
    return cache[k]
def cover(n, p, ppm):
    m1 = match(n, p, ppm); m2 = m1 | match(n, ph(p, (-1, 1, 2, 3)), ppm) | match(n, p - 2 * M_H_ATOM, ppm)
    return m1, m2, m2 | match(n, loss_targets(p, list(NEUTRAL_LOSSES)), ppm)
A, F = [], []
for i, q in enumerate(mols):
    decoy = min([o for o in mols if o != q and form[o] != form[q]], key=lambda o: abs(mass[o] - mass[q]))
    P = {"true": (pieces_of(ans.ik14[q]), mass[q]), "decoy": (pieces_of(ans.ik14[decoy]), mass[decoy])}
    if any(v[0] is None for v in P.values()): continue
    riv = [r for r in (pieces_of(k) for k in rivals[q]) if r is not None]
    for row, ad in zip(qr.rows[q], qr.adducts[q], strict=True):
        mz, it = lib.spectrum(int(row)); pmz = float(lib.meta.precursor_mz.iat[int(row)])
        keep = mz < pmz - 1.5; mz, it = mz[keep], it[keep]
        if len(it) == 0: continue
        if len(it) > 32:
            top = np.argpartition(-it, 31)[:32]; mz, it = mz[top], it[top]
        it = it / it.max(); tot = it.sum()
        meas = chem.neutral_mass(pmz, str(ad)); n = mz - (pmz - meas)
        quant = np.argsort(np.argsort(it)) / max(len(it) - 1, 1)
        for which, (p, mtheo) in P.items():
            err = (meas - mtheo) / mtheo  # the candidate's implied calibration error
            ncal = n * (1 - err)
            for ppm in (3.0, 5.0, 10.0, 20.0):
                for cal, nn in (("raw", n), ("calibrated", ncal)):
                    m1, m2, m3 = cover(nn, p, ppm)
                    A.append({"split": ans.split[q], "which": which, "ppm": ppm, "cal": cal, "pieces": it[m1].sum() / tot,
                              "pieces_H": it[m2].sum() / tot, "losses": it[m3].sum() / tot, "err_ppm": err * 1e6})
        if len(riv) >= 3:
            p = P["true"][0]; _, mH, _ = cover(n, p, 20.0)
            cnt = sum(cover(n, r, 20.0)[1].astype(int) for r in riv)
            for name, sel in (("unique", mH & (cnt == 0)), ("minority", mH & (cnt > 0) & (cnt < len(riv) / 2)), ("shared", mH & (cnt >= len(riv) / 2)), ("unexplained", ~mH)):
                if sel.any():
                    F.append({"split": ans.split[q], "cls": name, "n_peaks": int(sel.sum()), "mean_quantile": float(quant[sel].mean()),
                              "mean_rel_height": float(it[sel].mean()), "share_in_top5": float(np.isin(np.flatnonzero(sel), np.argsort(-it)[:5]).mean())})
    if (i + 1) % 100 == 0: print(f"  {i + 1}/{len(mols)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
A, F = pd.DataFrame(A), pd.DataFrame(F); A.to_parquet("build/frag_meas_A2.parquet"); F.to_parquet("build/frag_meas_F2.parquet")
print("\n== A2 cumulative explained intensity (%), raw vs precursor-calibrated peaks; excess = true - decoy")
print("precursor ppm error of the TRUE molecule: median %.1f, IQR %.1f..%.1f, |err| > 10 ppm: %.1f%%" % tuple([*A[(A.which == "true") & (A.ppm == 20) & (A.cal == "raw")].err_ppm.quantile([0.5, 0.25, 0.75]).tolist(), (A[(A.which == "true") & (A.ppm == 20) & (A.cal == "raw")].err_ppm.abs() > 10).mean() * 100]))
rows = []
for split in ["np_tune", "np_holdout", "nplib_holdout"]:
    for ppm in (3.0, 5.0, 10.0, 20.0):
        for cal in ("raw", "calibrated"):
            s = A[(A.split == split) & (A.ppm == ppm) & (A.cal == cal)].groupby("which")[["pieces", "pieces_H", "losses"]].mean()
            ex = s.loc["true"] - s.loc["decoy"]
            rows.append({"split": split, "ppm": ppm, "cal": cal, "pieces_H true": s.loc["true"].pieces_H, "pieces_H decoy": s.loc["decoy"].pieces_H, "pieces_H excess": ex.pieces_H, "losses excess": ex.losses})
print((pd.DataFrame(rows).set_index(["split", "ppm", "cal"]) * 100).round(1).to_string())
print("\n== F2 where the discriminative peaks sit (true molecule vs its same-formula rivals, 20 ppm); quantile 0 = weakest kept peak, 1 = base peak")
g = F.groupby(["split", "cls"]).apply(lambda s: pd.Series({"peaks_per_spectrum": s.n_peaks.mean(), "mean_quantile": np.average(s.mean_quantile, weights=s.n_peaks), "mean_rel_height": np.average(s.mean_rel_height, weights=s.n_peaks), "share_in_top5": np.average(s.share_in_top5, weights=s.n_peaks)}))
print(g.round(3).to_string()); print(f"\ndone in {(time.time() - t0) / 60:.1f} min")
