"""Does the cleavage forward model separate a small molecule from its isomers?

    python scripts/cleavage_rank_check.py --model artifacts/models/cleavage_small \
        --splits e180_holdout np_tune --max-heavy 15 --decoys 30

Validation queries (structures never used for training the forward model) with <= --max-heavy
heavy atoms and a protonated / deprotonated adduct. Sim-class-2 view: candidates = DB isomers of
the true formula in the ±10 ppm window (<= --decoys sampled). Each candidate gets
  fwd_cos   cosine between the model's predicted single-cleavage spectrum (event probabilities
            placed at the event masses, any H shift in ±2) and the observed spectrum
  frag_w    the static fragmenter's depth-weighted explained share (casmi.fragment), for reference
  combo     fwd_cos + frag_w
and the true structure's rank under each is reported against random. Every candidate's scores
are kept in the JSON records (true structure first) for offline recombination.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build_queries  # noqa: E402

from casmi import chem  # noqa: E402
from casmi.candidates.baseline import query_mass  # noqa: E402
from casmi.candidates.db import CandidateDB  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.formula import M_H, M_PROTON  # noqa: E402
from casmi.fragment import FragmentScorer  # noqa: E402
from casmi.models.cleavage import (  # noqa: E402
    CleavageConfig,
    CleavageModel,
    event_masses,
    molecule_tensors,
)

EASY_ADDUCTS = ("[M+H]+", "[M-H]-")


class ForwardScorer:
    def __init__(self, path: str, ppm: float = 15.0, min_da: float = 0.003):
        cfg = json.loads((Path(path) / "config.json").read_text())["model"]
        self.model = CleavageModel(CleavageConfig(**cfg))
        self.model.load_state_dict(torch.load(Path(path) / "model.pt", map_location="cpu"))
        self.model.eval()
        self.ppm, self.min_da = ppm, min_da
        self._cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray] | None] = {}

    @torch.no_grad()
    def predict(self, smiles: str, positive: bool, precursor_mz: float, ce: float = -1.0):
        key = (smiles, int(positive), round(float(ce), 1))
        if key not in self._cache:
            em = event_masses(smiles)
            cond = np.array(
                [float(positive), ce / 100.0 if ce >= 0 else -1.0, float(np.log(precursor_mz))],
                np.float32,
            )
            tens = molecule_tensors(smiles, cond)
            if em is None or tens is None:
                self._cache[key] = None
            else:
                p = self.model(*tens).exp()[0].numpy()
                p = np.where(np.isnan(em), 0.0, p)
                self._cache[key] = (p, em)
        return self._cache[key]

    def score(self, smiles: str, spectra, precursor_mz, adducts, ces=None) -> float:
        """Mean over spectra of cos(sqrt predicted, sqrt observed) over *distinct* fragment
        masses: event probabilities are summed per mass (10 mDa bins) first, so identical
        fragments reached by different events count once, then each mass is matched to the best
        observed peak within tolerance over H shifts -2..+2."""
        vals = []
        ces = ces if ces is not None else [-1.0] * len(spectra)
        for (mz, it), pmz, add, ce in zip(spectra, precursor_mz, adducts, ces, strict=True):
            pos = chem.parse_adduct(add).charge > 0
            pred = self.predict(smiles, pos, float(pmz), float(ce))
            if pred is None:
                continue
            p, em = pred
            sign = 1.0 if pos else -1.0
            hist: dict[int, float] = {}
            for e in np.flatnonzero(p > 1e-4):
                key = int(round(em[e] * 100))
                hist[key] = hist.get(key, 0.0) + float(p[e])
            if not hist:
                vals.append(0.0)
                continue
            masses = np.array(list(hist), float) / 100.0
            probs = np.array(list(hist.values()), float)
            obs = np.zeros(len(masses))
            mz = np.asarray(mz)
            it = np.asarray(it)
            for i, m0 in enumerate(masses):
                best = 0.0
                for h in range(-2, 3):
                    target = m0 + sign * M_PROTON + h * M_H
                    tol = max(target * self.ppm * 1e-6, self.min_da)
                    j = np.searchsorted(mz, target - tol)
                    k = np.searchsorted(mz, target + tol, side="right")
                    if k > j:
                        best = max(best, float(it[j:k].max()))
                obs[i] = best
            if obs.sum() <= 0:
                vals.append(0.0)
                continue
            a, b = np.sqrt(probs), np.sqrt(obs / obs.sum())
            vals.append(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
        return float(np.mean(vals)) if vals else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/models/cleavage_small")
    ap.add_argument(
        "--pack", default="", help="query pack (scripts/make_query_pack.py) instead of library + DB"
    )
    ap.add_argument("--splits", nargs="*", default=["e180_holdout", "np_tune"])
    ap.add_argument("--max-heavy", type=int, default=15)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--decoys", type=int, default=30)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--max-spectra", type=int, default=4)
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--out", default="artifacts/eval/cleavage_rank_check.json")
    args = ap.parse_args()

    t0 = time.time()
    fwd = ForwardScorer(args.model)
    frag = FragmentScorer()
    tasks = []  # (split, qid, n_isomers, true_smiles | None, decoys, spectra, prec, add)
    if args.pack:
        pack = pd.read_parquet(args.pack)
        pack = pack[pack.split.isin(args.splits) & (pack.n_heavy <= args.max_heavy)]
        for p in pack.itertuples(index=False):
            spectra = [
                (np.asarray(m, float), np.asarray(i, float))
                for m, i in zip(p.mz, p.intensity, strict=True)
            ][: args.max_spectra]
            k = len(spectra)
            ces = list(p.ce[:k]) if hasattr(p, "ce") else [-1.0] * k
            tasks.append(
                (
                    p.split,
                    p.qid,
                    int(p.n_isomers),
                    p.true_smiles_db if p.in_window else None,
                    list(p.decoys),
                    spectra,
                    np.asarray(p.precursor_mz[:k], float),
                    list(p.adducts[:k]),
                    ces,
                )
            )
    else:
        lib = SpectralLibrary(args.library)
        # queries from the library index alone (same row order as train.parquet, no 3 GB read)
        st_lib = pd.read_parquet(Path(args.library) / "structures.parquet")
        st_lib = st_lib.drop_duplicates("ik14")
        rows = lib.meta.assign(
            normalized_smiles=lib.meta.ik14.map(dict(zip(st_lib.ik14, st_lib.smiles, strict=True)))
        )
        sd = Path(args.split_dir)
        assign = pd.read_parquet(sd / "row_assign.parquet")
        struct = pd.read_parquet(sd / "structures.parquet")
        queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
        db = CandidateDB(args.db, meta=None)
        for q in queries:
            m = Chem.MolFromSmiles(q.smiles)
            easy = [i for i, a in enumerate(q.adducts) if a in EASY_ADDUCTS]
            if m is None or m.GetNumAtoms() > args.max_heavy or not easy:
                continue
            key = chem.inchikey14(q.smiles)
            true_f = chem.formula(q.smiles)
            win = db.query(query_mass(q.precursor_mz, q.adducts), ppm=args.ppm)
            iso = win[win.formula == true_f]
            is_true = np.array([chem.inchikey14(s) == key for s in iso.smiles])
            sel = easy[: args.max_spectra]
            tasks.append(
                (
                    q.split,
                    q.qid,
                    int(len(iso)),
                    iso.smiles[is_true].iloc[0] if is_true.any() else None,
                    iso.smiles[~is_true].tolist(),
                    [lib.spectrum(r) for r in q.rows[sel]],
                    q.precursor_mz[sel],
                    [q.adducts[i] for i in sel],
                    [-1.0] * len(sel),
                )
            )
    print(f"{len(tasks)} queries; loaded in {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    recs = []
    for split in args.splits:
        qs = [tk for tk in tasks if tk[0] == split]
        if args.n and len(qs) > args.n:
            qs = [qs[i] for i in sorted(rng.choice(len(qs), args.n, replace=False))]
        t1 = time.time()
        for _, qid, n_iso, true_smi, dec, spectra, prec, add, ces in qs:
            if true_smi is None:
                recs.append({"split": split, "qid": qid, "in_window": False})
                continue
            if len(dec) > args.decoys:
                dec = [dec[i] for i in rng.choice(len(dec), args.decoys, replace=False)]
            rec = {
                "split": split,
                "qid": qid,
                "in_window": True,
                "n_isomers": n_iso,
                "n_decoys": len(dec),
            }

            cands = [true_smi, *dec]
            raw = {
                "fwd_cos": np.array([fwd.score(s, spectra, prec, add, ces) for s in cands], float),
                "frag_w": np.array(
                    [frag.score(s, spectra, prec, add)["share_w"] for s in cands], float
                ),
            }
            raw["combo"] = np.nan_to_num(raw["fwd_cos"]) + np.nan_to_num(raw["frag_w"])
            rec["scores"] = {
                k: [None if np.isnan(x) else float(x) for x in v] for k, v in raw.items()
            }
            for name, v in raw.items():
                st = v[0]
                others = v[1:]
                others = others[~np.isnan(others)]
                if np.isnan(st):
                    rec[f"{name}_rank"] = np.nan
                    continue
                higher = int((others > st + 1e-9).sum())
                tied = int((np.abs(others - st) <= 1e-9).sum())
                rec[f"{name}_true"] = st
                rec[f"{name}_rank"] = 1 + higher + tied / 2
            recs.append(rec)
        dt = (time.time() - t1) / max(1, len(qs))
        print(f"{split}: {len(qs)} queries, {dt:.2f} s/query", flush=True)

    df = pd.DataFrame(recs)
    out = []
    for split, d in df.groupby("split"):
        dd = d[d.in_window & (d.n_decoys > 0)]
        rec = {
            "split": split,
            "n": int(len(d)),
            "true_in_window": float(d.in_window.mean()),
            "with_decoys": int(len(dd)),
            "isomers_median": float(dd.n_isomers.median()) if len(dd) else np.nan,
            "random_mrr": float((1 / (dd.n_decoys + 1)).mean()) if len(dd) else np.nan,
        }
        for name in ("fwd_cos", "frag_w", "combo"):
            r = dd[f"{name}_rank"].dropna()
            rec[f"{name}_mrr"] = float((1 / r).mean()) if len(r) else np.nan
            rec[f"{name}_top1"] = float((r <= 1).mean()) if len(r) else np.nan
        out.append(rec)
    table = pd.DataFrame(out).set_index("split").T
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    payload = {"args": vars(args), "summary": out, "records": recs}
    Path(args.out).write_text(json.dumps(payload, indent=1, default=float))
    print(f"-> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
