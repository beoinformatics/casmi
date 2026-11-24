"""Side by side: ICEBERG (reference package, MassSpecGym weights) vs Learned Physics on the
within-formula gate queries (artifacts/cmp/count_queries.pkl, the candidates of the curve gate).

Diagnostic only. The ICEBERG package (data/external/refpkg/casmi26-iceberg, ms-pred MIT code +
MassSpecGym weights, packaged by a public notebook author) runs as its own subprocess with its own
RDKit 2025.03; nothing of it is imported here. ICEBERG covers positive [M+H]+ / [M+Na]+ only;
its score is the mean entropy similarity over the covered spectra (higher is better).

    python scripts/iceberg_gate.py run  --out build/ice_gate.json      # resumable via the runner's budget
    python scripts/iceberg_gate.py report --ice build/ice_gate.json --gate build/gate_w256s.parquet
"""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.chem import adduct_from_mass  # noqa: E402

PKG = Path("data/external/refpkg/casmi26-iceberg")


def build_items(queries, instruments, qids):
    items = []
    for qid in qids:
        spectra, cands = queries[qid]
        insts = instruments.get(qid) or [None] * len(spectra)
        mw = Descriptors.ExactMolWt(Chem.MolFromSmiles(cands[0][1]))
        sp = []
        for (mz, it, prec, sign, ce), inst in zip(spectra, insts):
            add = adduct_from_mass(prec, mw) or ""
            sp.append(
                dict(
                    mz=[float(v) for v in mz],
                    it=[float(v) for v in it],
                    prec=float(prec),
                    adduct=add,
                    mode="positive" if sign > 0 else "negative",
                    instrument=inst or "",
                    ce_ev=[float(ce)] if ce and ce > 0 else [],
                    ce_units="eV",
                )
            )
        sp = [s for s in sp if s["mode"] == "positive" and s["adduct"] in ("[M+H]+", "[M+Na]+")]
        items.append(dict(mid=qid, spectra=sp, cands=[s for _, s in cands]))
    return items


def run(a):
    queries = pickle.load(open(a.queries, "rb"))
    inst = pickle.load(open(a.instruments, "rb"))
    qids = sorted(pd.read_parquet(a.gate, columns=["qid"]).qid.unique())[: a.limit or None]
    items = [it for it in build_items(queries, inst, qids) if it["spectra"]]
    out = Path(a.out)
    done = json.load(open(out)) if out.exists() else {}
    todo = [it for it in items if it["mid"] not in done or all(v is None for v in done[it["mid"]].values())]
    print(f"{len(items)} covered queries, {len(todo)} to score", flush=True)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    fin, fout = work / "in.json", work / "out.json"
    for i in range(0, len(todo), a.chunk):
        json.dump(todo[i : i + a.chunk], open(fin, "w"))
        cmd = [sys.executable, str(PKG / "ice_runner.py"), str(PKG), str(fin), str(fout),
               "--device", "cpu", "--budget", str(a.budget), "--site", str(work / "site"),
               "--threads", str(a.threads)]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, text=True)
        if not fout.exists():
            print(r.stdout[-2000:], r.stderr[-2000:])
            sys.exit(1)
        done.update(json.load(open(fout)))
        json.dump(done, open(out, "w"))
        meta = json.load(open(str(fout) + ".meta.json"))
        print(f"{min(i + a.chunk, len(todo))}/{len(todo)}  {meta.get('status')}  "
              f"{meta.get('seconds')} s  {meta.get('pred_per_s')} pred/s", flush=True)  # fmt: skip


def _rr(scores, truth_mask):
    """Reciprocal rank of the truth; ties counted pessimistically-averaged; NaN scores go last."""
    s = np.where(np.isfinite(scores), scores, -np.inf)
    t = s[truth_mask][0]
    better, ties = (s > t).sum(), (s == t).sum() - 1
    return 1.0 / (1 + better + ties / 2)


def _z(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2 or np.nanstd(x[ok]) == 0:
        return np.zeros_like(x)
    return np.where(ok, (x - x[ok].mean()) / x[ok].std(ddof=1), 0.0)


def report(a):
    ice = json.load(open(a.ice))
    queries = pickle.load(open(a.queries, "rb"))
    g = pd.read_parquet(a.gate, columns=["qid", "ik14", "skipped", "curve_ll", "base_ll"])
    w = pd.read_parquet(a.scores, columns=["qid", "ik14", "is_answer"])
    g = g[~g.skipped.astype(bool)].merge(w, on=["qid", "ik14"])
    split = {q: ("np" if q in set(pd.read_csv(a.np_qids).qid) else "nplib") for q in g.qid.unique()} if a.np_qids else {}
    rows = []
    for qid, d in g.groupby("qid"):
        if qid not in ice or not d.is_answer.any():
            continue
        smi = dict(queries[qid][1])
        iv = np.array([ice[qid].get(smi.get(k)) if ice[qid].get(smi.get(k)) is not None else np.nan for k in d.ik14], float)
        if np.isfinite(iv).sum() < 2:
            continue
        tm = d.is_answer.values
        lp = d.curve_ll.values.astype(float)
        f = Chem.MolFromSmiles(smi[d.ik14[tm].iloc[0]])
        rows.append(
            dict(
                qid=qid,
                split=split.get(qid, ""),
                n=len(d),
                has_n=any(at.GetSymbol() == "N" for at in f.GetAtoms()),
                heavy=f.GetNumHeavyAtoms(),
                lp=_rr(lp, tm),
                ice=_rr(iv, tm),
                fuse=_rr(_z(lp) + _z(iv), tm),
                simple=_rr(d.base_ll.values.astype(float), tm),
            )
        )
    r = pd.DataFrame(rows)
    r.to_csv(a.out_csv, index=False)
    print(f"queries with ICEBERG scores: {len(r)}  (MRR within formula, 0-1, higher is better)")
    for name, s in [("all", r)] + [(f"split {k}", v) for k, v in r.groupby("split")] + \
            [("contains N" if k else "CHO only", v) for k, v in r.groupby("has_n")]:  # fmt: skip
        print(f"  {name:12s} n={len(s):3d}  Learned {s.lp.mean():.3f}  ICEBERG {s.ice.mean():.3f}  "
              f"fused {s.fuse.mean():.3f}  Simple {s.simple.mean():.3f}")  # fmt: skip
    print(f"  LP better {np.mean(r.lp > r.ice):.0%}, ICEBERG better {np.mean(r.ice > r.lp):.0%}, tie {np.mean(r.ice == r.lp):.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--instruments", default="artifacts/cmp/count_query_instruments.pkl")
    ap.add_argument("--scores", default="artifacts/cmp/count_var.parquet")
    ap.add_argument("--gate", default="build/gate_w256s.parquet")
    ap.add_argument("--out", default="build/ice_gate.json")
    ap.add_argument("--ice", default="build/ice_gate.json")
    ap.add_argument("--np-qids", default="")
    ap.add_argument("--out-csv", default="build/ice_vs_lp.csv")
    ap.add_argument("--work", default="build/ice_work")
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--budget", type=float, default=3600)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
