"""Within-formula gate for the formula-word model (meta/plan_formula_words.md, stage 4), and the
ensemble with Learned Physics and the peak-fragment models.

``score``: for every query of the within-formula gate (artifacts/cmp/count_queries.pkl: the
same queries and same-formula candidates as the curve and Dcut gates), the formula-word
log-likelihood of each candidate (mean over the query's high-resolution spectra; top 64 peaks in
50 .. precursor - 0.5, as in training) -> build/fw_gate_<tag>.parquet (qid, ik14, fw_ll).

``report``: within-formula MRR (0-1, higher is better) of each model alone and of z-score sums
with EQUAL weights (no fitting on the holdout), per split; per-query diversity (share of queries
each model ranks first, rank correlation of reciprocal ranks) and the oracle (best model per
query) as the upper bound of any combination.

    python scripts/formulaword_gate.py score --tag v1 \
        --model artifacts/models/formulaword_v1/model.pt
    python scripts/formulaword_gate.py report --tag v1
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.chem import adduct_from_mass  # noqa: E402
from casmi.formula_words import LOW  # noqa: E402
from casmi.io import low_precision  # noqa: E402
from casmi.models.featurize import INSTRUMENTS  # noqa: E402
from casmi.models.formulaword import WordConfig, WordModel, collate, spectrum_example, spectrum_ll  # noqa: E402
from casmi.models.fragapp import mol_graph  # noqa: E402

RDLogger.DisableLog("rdApp.*")
MAX_PEAKS = 64


def load_model(path: str) -> WordModel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = WordModel(WordConfig(**ck.get("cfg", {})))
    m.load_state_dict(ck["state"])
    return m.eval()


def score(a) -> None:
    torch.set_num_threads(a.threads)
    model = load_model(a.model)
    Q = pickle.load(open(a.queries, "rb"))
    inst = pickle.load(open(a.instruments, "rb"))
    rows, t0 = [], time.time()
    items_q = list(Q.items())[: a.limit or None]
    for n, (qid, (spectra, cands)) in enumerate(items_q, 1):
        fams = inst.get(qid) or ["other"] * len(spectra)
        m0 = Chem.MolFromSmiles(cands[0][1])
        mw = Descriptors.ExactMolWt(m0) if m0 is not None else None
        prepared = []
        for (mz, it, prec, sign, ce), fam in zip(spectra, fams, strict=True):
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz) or low_precision(mz) or mw is None:
                continue
            ad = adduct_from_mass(prec, mw)
            ok = (mz >= LOW) & (mz < prec - 0.5) & (it > 0)
            if ad is None or not ok.any():
                continue
            w = it[ok] ** 2
            w = w / w.sum()
            top = np.argsort(-w, kind="stable")[:MAX_PEAKS]
            code = INSTRUMENTS.index(fam) if fam in INSTRUMENTS else INSTRUMENTS.index("other")
            prepared.append((mz[ok][top], w[top], float(prec), ad, float(ce), code, sign > 0))
        for ik, smi in cands:
            m = Chem.MolFromSmiles(smi)
            g = mol_graph(smi) if m is not None else None
            items = []
            if g is not None and prepared:
                f = CalcMolFormula(m)
                for pmz, pw, prec, ad, ce, code, pos in prepared:
                    ex = spectrum_example(
                        smi, f, pmz, pw, prec, ad, ce, code, pos, a.max_words, graph=g,
                        curve=model.cfg.curve,
                    )  # fmt: skip
                    if ex is not None:
                        items.append(ex)
            if items:
                with torch.no_grad():
                    ll = float(spectrum_ll(model, collate(items)).mean())
            else:
                ll = np.nan
            rows.append({"qid": qid, "ik14": ik, "fw_ll": ll})
        if n % 25 == 0:
            print(f"{n}/{len(items_q)} queries, {time.time() - t0:.0f} s", flush=True)
    out = Path(f"build/fw_gate_{a.tag}.parquet")
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"-> {out} ({time.time() - t0:.0f} s)")


def z(x: pd.Series) -> pd.Series:
    x = x.astype(float)
    sd = x.std()
    return ((x - x.mean()) / (sd if sd and np.isfinite(sd) else 1.0)).fillna(-3.0)


def rr(s: np.ndarray, a: np.ndarray) -> float:
    s = np.nan_to_num(np.asarray(s, float), nan=-np.inf)
    t = s[a].max()
    gt, eq = int((s > t).sum()), int((s == t).sum()) - 1
    return float(np.mean(1 / np.arange(gt + 1, gt + eq + 2)))  # ties: random order


def report(a) -> None:
    w = pd.read_parquet(
        "artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"]
    )
    fw = pd.read_parquet(f"build/fw_gate_{a.tag}.parquet")
    lp = pd.read_parquet("build/gate_w256s.parquet", columns=["qid", "ik14", "skipped", "curve_ll"])
    lp = lp[~lp.skipped.astype(bool)].rename(columns={"curve_ll": "LP"})[["qid", "ik14", "LP"]]
    w = w.merge(fw.rename(columns={"fw_ll": "FW"}), on=["qid", "ik14"]).merge(
        lp, on=["qid", "ik14"]
    )
    for m in ("D", "Dphys", "Dcut"):
        p = pd.read_parquet(f"artifacts/cmp/peakatom_{m}.parquet", columns=["qid", "ik14", "sim"])
        w = w.merge(
            p.drop_duplicates(["qid", "ik14"]).rename(columns={"sim": m}),
            on=["qid", "ik14"],
            how="left",
        )
    w = w[
        w.groupby("qid").is_answer.transform("any") & ~w.groupby("qid").is_answer.transform("all")
    ]
    g = w.groupby("qid")
    for m in ("FW", "LP", "D", "Dphys", "Dcut"):
        w[f"z{m}"] = g[m].transform(z)
    combos = {
        "FW alone": ["zFW"],
        "LP alone": ["zLP"],
        "Dcut alone": ["zDcut"],
        "shipped: D + Dphys + LP": ["zD", "zDphys", "zLP"],
        "Dcut + LP": ["zDcut", "zLP"],
        "FW + LP": ["zFW", "zLP"],
        "FW + Dcut": ["zFW", "zDcut"],
        "FW + LP + Dcut": ["zFW", "zLP", "zDcut"],
        "FW + D + Dphys + LP": ["zFW", "zD", "zDphys", "zLP"],
    }
    rows = []
    for qid, x in w.groupby("qid"):
        ans = x.is_answer.to_numpy()
        rec = {"qid": qid, "split": x.split.iloc[0]}
        for name, cols in combos.items():
            rec[name] = rr(x[cols].sum(1).to_numpy(), ans)
        rows.append(rec)
    r = pd.DataFrame(rows)
    names = list(combos)
    t = pd.concat(
        [r[names].mean().rename("all")]
        + [v[names].mean().rename(n) for n, v in r.groupby("split")],
        axis=1,
    )
    t.loc["n queries"] = [len(r)] + [len(v) for _, v in r.groupby("split")]
    print(f"within-formula MRR (0-1, higher is better), equal-weight z-sums; {len(r)} queries")
    print(t.round(3).to_string())
    rng = np.random.default_rng(0)
    for name in ("FW + LP + Dcut", "FW + LP", "FW + D + Dphys + LP"):
        for ref in ("Dcut + LP", "shipped: D + Dphys + LP"):
            d = (r[name] - r[ref]).to_numpy()
            bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"  {name} - {ref}: {d.mean():+.3f} ({lo:+.3f}..{hi:+.3f})")
    alone = ["FW alone", "LP alone", "Dcut alone"]
    print("\ndiversity (per query): share ranked first, and Spearman of reciprocal ranks")
    print("  first:", {k: round(float((r[k] == 1).mean()), 3) for k in alone})
    print(r[alone].corr("spearman").round(2).to_string())
    print(f"  oracle (best of the three per query): {r[alone].max(1).mean():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "report"])
    ap.add_argument("--model", default="artifacts/models/formulaword_v1/model.pt")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--max-words", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N queries")
    # the gate by default; the gate-identical dev set: artifacts/cmp/dev_np_tune_{queries.pkl,
    # instruments.pkl,var.parquet} (scripts/build_dev_set.py)
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--instruments", default="artifacts/cmp/count_query_instruments.pkl")
    a = ap.parse_args()
    score(a) if a.cmd == "score" else report(a)


if __name__ == "__main__":
    main()
