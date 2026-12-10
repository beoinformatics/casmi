"""GLACIER instrument-gap diagnostic: inputs (build) and analysis (report).

Question: does the stock GLACIER checkpoint (MassSpecGym: [M+H]+, Orbitrap/QTOF) predict timsTOF
[M+H]+ spectra worse than Orbitrap / QTOF spectra of the SAME structures? If yes, a timsTOF
fine-tune is justified; if not, skip it.

build: per structure, one runner item per condition, all with the same candidate list
(truth + up to N same-formula decoys from the candidate DB):
  tims      timsTOF spectra, runner's default token (QTOF)
  tims_orb  the same timsTOF spectra with the Orbitrap token (zero-training probe)
  orbi      Orbitrap / FT spectra from other libraries (token Orbitrap)
  qtof      non-timsTOF TOF spectra (token QTOF)
Structures: all np_tune + np_holdout (enveda-np-examples) and a sample of e180_holdout
(drug-like, enveda-180 timsTOF). No training or tuning happens, so using holdout structures is fine.

report: reads the runner's out.json; per condition and group (np / e180, in MassSpecGym or not):
truth score (mean entropy similarity, higher better) and the truth's within-candidate MRR
(higher better), plus paired truth-score differences on structures covered by both conditions.

    python scripts/glacier_diag.py build --out build/glacier_diag
    python scripts/glacier_diag.py report --out build/glacier_diag \
        --res build/glacier_diag/out/gl_out.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def instr_family(s):
    """= gl_runner.instr_family (0 timsTOF, 1 Orbitrap/FT, 2 TOF, 3 IT, 4 QQQ, 5 other)."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return 5
    t = str(s).lower()
    if "timstof" in t:
        return 0
    if any(
        k in t
        for k in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr")
    ):
        return 1
    if "tof" in t:
        return 2
    if "trap" in t or "qit" in t or "lit" in t:
        return 3
    if "qq" in t or "quattro" in t or "triple" in t:
        return 4
    return 5


# train adduct name -> ms-pred's name (ion2onehot_pos slot 9)
NEG_NAME = {"[M+CH2O2-H]-": "[M+CHO2]-"}
NEG_CONDS = {"[M-H]-": "negmh", "[M+CH2O2-H]-": "negfa"}


def _spec(r, instr=None):
    sp = dict(
        mz=[float(x) for x in r.ms2_mzs],
        it=[float(x) for x in r.ms2_normalized_intensities],
        prec=float(r.precursor_mz),
        adduct=NEG_NAME.get(r.adduct, r.adduct),
        mode="negative" if str(r.adduct).endswith("-") else "positive",
        instrument=str(r.instrument_type),
        ce_ev=[float(x) for x in r.collision_energy_ev]
        if r.collision_energy_ev is not None
        else None,
        ce_orig=None if r.collision_energy_orig is None else str(r.collision_energy_orig),
        ce_units=None
        if r.collision_energy_orig_units is None
        else str(r.collision_energy_orig_units),
    )
    if instr:
        sp["instr"] = instr
    return sp


def build(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    st = pd.read_parquet("artifacts/splits/structures.parquet")
    np_ik = set(st.ik14[st.split.isin(["np_tune", "np_holdout"])])
    e180_all = st.ik14[st.split == "e180_holdout"].tolist()
    nplib_all = st.ik14[st.split == "nplib_holdout"].tolist()

    ik = pd.read_parquet(
        "artifacts/train_ik14.parquet", columns=["normalized_smiles", "ik14", "formula"]
    )
    ik = ik.drop_duplicates("normalized_smiles")
    meta = pq.read_table(
        "data/raw/train.parquet",
        columns=["ingest_lib", "normalized_smiles", "instrument_type", "adduct", "ionization_mode"],
    ).to_pandas()
    meta["row"] = np.arange(len(meta))
    adducts = ["[M+H]+", *NEG_CONDS] if a.neg else ["[M+H]+"]
    meta = meta[meta.adduct.isin(adducts)]
    meta = meta.merge(ik, on="normalized_smiles", how="left")
    meta = meta[meta.ik14.isin(np_ik | set(e180_all) | set(nplib_all))]
    meta["fam"] = meta.instrument_type.map(instr_family)
    meta["cond"] = meta.fam.map({0: "tims", 1: "orbi", 2: "qtof"})
    if a.neg:  # --neg: one positive reference condition, two negative ones (any instrument)
        meta["cond"] = np.where(meta.adduct == "[M+H]+", meta.cond.map(lambda c: "pos"), None)
        for ad, c in NEG_CONDS.items():
            meta.loc[meta.adduct == ad, "cond"] = c
    meta = meta.dropna(subset=["cond"])

    # e180: timsTOF structures (mostly unseen by GLACIER); nplib: Orbitrap / QTOF structures from
    # non-timsTOF libraries (NP-like). Together they separate the instrument gap from memorisation
    # of MassSpecGym structures (~98 % of the np structures are in MassSpecGym).
    have = meta.groupby("ik14").cond.agg(set)
    if a.neg:
        e180_ok = sorted(k for k in e180_all if k in have.index and "negmh" in have[k])
        nplib_ok = sorted(k for k in nplib_all if k in have.index and "negmh" in have[k])
    else:
        e180_ok = sorted(k for k in e180_all if k in have.index and "tims" in have[k])
        nplib_ok = sorted(k for k in nplib_all if k in have.index and have[k] & {"orbi", "qtof"})
    e180 = set(rng.choice(e180_ok, size=min(a.n_e180, len(e180_ok)), replace=False))
    nplib = set(rng.choice(nplib_ok, size=min(a.n_nplib, len(nplib_ok)), replace=False))
    keep = np_ik | e180 | nplib
    meta = meta[meta.ik14.isin(keep)]

    # cap spectra per (structure, condition), sampled with the seed
    meta = (
        meta.sample(frac=1.0, random_state=a.seed)
        .groupby(["ik14", "cond"], group_keys=False)
        .head(a.max_spectra)
        .sort_values("row")
    )
    from casmi.io import read_rows

    sub = read_rows(
        "data/raw/train.parquet",
        meta.row.values,
        [
            "ms2_mzs",
            "ms2_normalized_intensities",
            "precursor_mz",
            "collision_energy_ev",
            "collision_energy_orig",
            "collision_energy_orig_units",
        ],
    )
    sub.index = meta.index
    meta = meta.join(sub[[c for c in sub.columns if c not in meta.columns]])

    # candidates: truth + same-formula decoys from the candidate DB
    truth = meta.groupby("ik14").agg(
        smiles=("normalized_smiles", "first"), formula=("formula", "first")
    )
    db = pd.read_parquet("artifacts/db/candidates.parquet", columns=["ik14", "smiles", "formula"])
    db = db[db.formula.isin(set(truth.formula))]
    by_f = {f: g for f, g in db.groupby("formula")}
    items, info = [], []
    for k, t in truth.iterrows():
        g = by_f.get(t.formula)
        dec = [] if g is None else g[g.ik14 != k].smiles.tolist()
        if len(dec) > a.n_decoys:
            dec = list(rng.choice(dec, size=a.n_decoys, replace=False))
        cands = [t.smiles] + dec
        grp = "np" if k in np_ik else ("e180" if k in e180 else "nplib")
        conds = ("pos", "negmh", "negfa") if a.neg else ("tims", "tims_orb", "orbi", "qtof")
        for cond in conds:
            src = "tims" if cond == "tims_orb" else cond
            m = meta[(meta.ik14 == k) & (meta.cond == src)]
            if m.empty:
                continue
            instr = {"tims_orb": "Orbitrap", "orbi": "Orbitrap", "qtof": "QTOF"}.get(cond)
            mid = f"{cond}|{k}"
            items.append(
                dict(mid=mid, spectra=[_spec(r, instr) for r in m.itertuples()], cands=cands)
            )
            info.append(
                dict(
                    mid=mid,
                    ik14=k,
                    cond=cond,
                    group=grp,
                    n_spectra=len(m),
                    n_cands=len(cands),
                    truth=t.smiles,
                    libs=",".join(sorted(set(m.ingest_lib))),
                )
            )
    # tims conditions first: the runner stops at its budget, so the key comparison finishes first
    order = {"tims": 0, "orbi": 1, "qtof": 2, "tims_orb": 3, "negmh": 0, "pos": 1, "negfa": 2}
    idx = sorted(range(len(items)), key=lambda i: (order[info[i]["cond"]], info[i]["group"]))
    items = [items[i] for i in idx]
    info = pd.DataFrame([info[i] for i in idx])
    msg = set(pd.read_parquet("data/external/massspecgym/msg_ik14.parquet").ik14)
    info["in_msg"] = info.ik14.isin(msg)
    (out / "data").mkdir(exist_ok=True)
    json.dump(items, open(out / "data" / "gl_in.json", "w"))
    info.to_csv(out / "data" / "info.csv", index=False)
    print(
        info.groupby(["cond", "group"]).agg(
            n=("mid", "size"),
            spectra=("n_spectra", "sum"),
            cands=("n_cands", "mean"),
            in_msg=("in_msg", "mean"),
        )
    )
    print(
        "items", len(items), "predictions (upper bound, excl. CE buckets):", int(info.n_cands.sum())
    )


def report(a):
    info = pd.read_csv(Path(a.out) / "data" / "info.csv")
    res = json.load(open(a.res))
    tr, rr = [], []
    for r in info.itertuples():
        sc = res.get(r.mid) or {}
        t = sc.get(r.truth)
        vals = [v for v in sc.values() if v is not None]
        if t is None or not vals:
            tr.append(np.nan)
            rr.append(np.nan)
            continue
        tr.append(t)
        rr.append(1.0 / (1 + sum(v > t for v in vals)))  # ties count in the truth's favour
    info["truth_score"], info["rr"] = tr, rr
    ok = info.dropna(subset=["rr"])
    print(f"scored {len(ok)} / {len(info)} items")
    print("\nTruth score = mean entropy similarity, predicted vs observed (higher better);")
    print("MRR = truth's reciprocal rank among its candidates (higher better)\n")
    t = ok.groupby(["group", "in_msg", "cond"]).agg(
        n=("mid", "size"),
        truth_score=("truth_score", "mean"),
        mrr=("rr", "mean"),
        cands=("n_cands", "mean"),
    )
    print(t.round(3).to_string())
    base = "pos" if "pos" in set(ok.cond) else "tims"
    others = [c for c in ("orbi", "qtof", "tims_orb", "negmh", "negfa") if c in set(ok.cond)]
    print(f"\nPaired on the same structures (difference = cond - {base}, higher = cond better):")
    p = ok.pivot_table(
        index=["ik14", "group", "in_msg"], columns="cond", values=["truth_score", "rr"]
    )
    for c in others:
        for v in ("truth_score", "rr"):
            if (v, c) not in p.columns:
                continue
            d = (p[(v, c)] - p[(v, base)]).dropna()
            for (g, m), dd in d.groupby(level=["group", "in_msg"]):
                se = dd.std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else np.nan
                print(
                    f"  {c:8s} {v:11s} group={g:4s} in_msg={m!s:5s} n={len(dd):3d} "
                    f"diff={dd.mean():+.3f} ± {se:.3f}"
                )
    ok.to_csv(Path(a.out) / "report_rows.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "report"])
    ap.add_argument("--out", default="build/glacier_diag")
    ap.add_argument("--res", default=None)
    ap.add_argument("--n-e180", type=int, default=150)
    ap.add_argument("--n-nplib", type=int, default=150)
    ap.add_argument("--n-decoys", type=int, default=9)
    ap.add_argument("--max-spectra", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--neg", action="store_true", help="negative-mode conditions vs [M+H]+")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else report(a)


if __name__ == "__main__":
    main()
