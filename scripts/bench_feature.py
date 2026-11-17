"""Candidate bench: judge a candidate-level feature in minutes, without the fusion.

    python scripts/bench_feature.py --features frag_share_w frag_charge ce_order \
        --proton-model artifacts/models/proton_v1

Inputs: the honest ranker's ranked DB window per validation query (``evaluate.py --cfg
'{..., "dump_candidates": "..."}'``; top 30 with model score and answer flag) and the queries'
spectra in test.parquet format (``parity_test.py build``). For every feature: the value for each
candidate, then (a) pairwise accuracy = P(value(answer) > value(decoy)) over the windows that
contain the answer, (b) MRR of the window re-sorted by z(score) + w * z(feature) for several w
(w = 0 is the ranker alone), on all documented queries and on the novel bins. No fusion, no
retraining: a feature that cannot move the answer here will not move it there either.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from casmi import io  # noqa: E402
from casmi.candidates.learned import _ce_float  # noqa: E402
from casmi.energy import energy_features  # noqa: E402
from casmi.fragment import FragmentScorer  # noqa: E402

WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0)


def make_features(frag: FragmentScorer, fwd=None, ffm=None) -> dict:
    """name -> f(smiles, spectra, precursor_mz, adducts, ces) -> float (nan if not computable)."""

    def frag_feat(key):
        def f(smi, sp, pm, ad, ces):
            return frag.score(smi, sp[:4], pm[:4], ad[:4], ces=ces[:4])[key]

        return f

    def energy(key):
        def f(smi, sp, pm, ad, ces):
            return energy_features(frag, smi, sp, pm, ad, ces)[key]

        return f

    feats = {k: frag_feat(k) for k in ("share", "share_w", "share_p", "n_frac", "comp", "charge")}
    feats = {f"frag_{k}": v for k, v in feats.items()}
    feats["ce_order"] = energy("ce_order")
    feats["ce_low_share"] = energy("ce_low_share")
    if ffm is not None:
        feats["ffm_cos"] = lambda smi, sp, pm, ad, ces: ffm.score(
            smi, sp[:4], pm[:4], ad[:4], ces[:4]
        )
        feats["ffm_share"] = lambda smi, sp, pm, ad, ces: ffm.score_share(
            smi, sp[:4], pm[:4], ad[:4], ces[:4]
        )
        feats["ffm2_cos"] = lambda smi, sp, pm, ad, ces: ffm.score(
            smi, sp[:4], pm[:4], ad[:4], ces[:4], depth=2
        )
        feats["ffm2_share"] = lambda smi, sp, pm, ad, ces: ffm.score_share(
            smi, sp[:4], pm[:4], ad[:4], ces[:4], depth=2
        )
    if fwd is not None:
        feats["fwd_cos"] = lambda smi, sp, pm, ad, ces: fwd.score(
            smi, sp[:4], pm[:4], ad[:4], ces[:4]
        )
    return feats


def zs(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=np.nanmean(x) if np.isfinite(x).any() else 0.0)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default="artifacts/bench/cands.parquet")
    ap.add_argument("--test", default="artifacts/parity/test.parquet")
    ap.add_argument("--answers", default="artifacts/parity/answers_novelty.csv")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--features", nargs="*", default=["frag_share_w", "frag_charge"])
    ap.add_argument("--proton-model", default="")
    ap.add_argument("--fwd-model", default="")
    ap.add_argument(
        "--cleave-model", default="", help="with --proton-model: factorised forward model"
    )
    ap.add_argument("--condition", default="c2")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--out", default="artifacts/bench/feat.parquet")
    ap.add_argument("--no-resume", action="store_true", help="discard existing parts")
    args = ap.parse_args()
    t0 = time.time()

    cands = pd.read_parquet(args.cands)
    cands = cands[(cands.condition == args.condition) & (cands["rank"] <= args.top)]
    ans = pd.read_csv(args.answers).set_index("molecule_id")
    test = pd.read_parquet(args.test)
    pcfg = io.PreprocessConfig(
        **json.loads((Path(args.library) / "config.json").read_text())["preprocess"]
    )
    proton = None
    if args.proton_model:
        from casmi.models.proton import ProtonScorer

        proton = ProtonScorer(args.proton_model)
    fwd = None
    if args.fwd_model:
        from casmi.models.cleavage import ForwardScorer

        fwd = ForwardScorer(args.fwd_model)
    frag = FragmentScorer(cache_size=512, proton=proton)
    ffm = None
    if args.cleave_model and proton is not None:
        from casmi.models.ffm import FactorisedForward
        from casmi.models.proton import CleavageProbScorer

        ffm = FactorisedForward(proton, CleavageProbScorer(args.cleave_model))
    feats = make_features(frag, fwd, ffm)
    names = [f for f in args.features if f in feats]
    missing = [f for f in args.features if f not in feats]
    if missing:
        print(f"unknown features skipped: {missing}; available: {sorted(feats)}")

    spectra_of = {}
    for mid, g in test.groupby("molecule_id", sort=False):
        spectra_of[mid] = (
            io.preprocess_frame(g, pcfg),
            g.precursor_mz.to_numpy(float),
            g.adduct.tolist(),
            [_ce_float(v) for v in g.collision_energy_ev],
        )
    qids = [q for q in cands.qid.unique() if q in spectra_of]
    print(f"{len(qids)} queries, {len(cands):,} candidates, features {names}", flush=True)

    out = Path(args.out)
    parts_dir = out.with_suffix(".parts")
    meta_f = parts_dir / "features.json"
    done = set()
    if (
        parts_dir.exists()
        and not args.no_resume
        and meta_f.exists()
        and json.loads(meta_f.read_text()) == names
    ):
        prev = [pd.read_parquet(f) for f in sorted(parts_dir.glob("part-*.parquet"))]
        done = set(pd.concat(prev).qid) if prev else set()
        print(f"resume: {len(done)} queries already done", flush=True)
    elif parts_dir.exists():
        for f in parts_dir.glob("*"):
            f.unlink()
    parts_dir.mkdir(parents=True, exist_ok=True)
    meta_f.write_text(json.dumps(names))
    rows, n_part = [], len(list(parts_dir.glob("part-*.parquet")))

    def flush():
        nonlocal rows, n_part
        if rows:
            pd.concat(rows, ignore_index=True).to_parquet(
                parts_dir / f"part-{n_part:04d}.parquet", index=False
            )
            n_part += 1
            rows = []

    for k, (qid, g) in enumerate(cands[cands.qid.isin(qids)].groupby("qid", sort=False), 1):
        if qid in done:
            continue
        sp, pm, ad, ces = spectra_of[qid]
        vals = {n: [] for n in names}
        for smi in g.smiles:
            for n in names:
                try:
                    vals[n].append(float(feats[n](smi, sp, pm, ad, ces)))
                except Exception:
                    vals[n].append(float("nan"))
        for n in names:
            g = g.assign(**{n: vals[n]})
        rows.append(g)
        if k % 25 == 0:
            flush()  # checkpoint
        if k % 50 == 0:
            print(f"  {k}/{len(qids)} queries ({(time.time() - t0) / k:.1f} s/query)", flush=True)
    flush()
    df = pd.concat(
        [pd.read_parquet(f) for f in sorted(parts_dir.glob("part-*.parquet"))], ignore_index=True
    )
    df.to_parquet(out, index=False)

    doc = ans.documented.to_dict() if "documented" in ans else {}
    nov = ans.max_tan_train.to_dict() if "max_tan_train" in ans else {}
    df["documented"] = df.qid.map(doc).fillna(True).astype(bool)
    df["novel"] = df.qid.map(nov).fillna(1.0) < 0.7
    df["nplib"] = df.split == "nplib_holdout"
    print(
        f"\ncondition {args.condition}; windows with the answer in the top {args.top}: "
        f"{df.groupby('qid').is_answer.any().mean():.2f}"
    )
    for n in names:
        print(f"\n== {n}")
        # pairwise accuracy over windows with the answer and a finite value for it
        acc, cnt = [], 0
        for _, g in df[df.documented].groupby("qid"):
            a = g[g.is_answer]
            if len(a) != 1 or not np.isfinite(a[n].iat[0]):
                continue
            d = g[~g.is_answer][n].to_numpy()
            d = d[np.isfinite(d)]
            if len(d):
                acc.append(float(np.mean(a[n].iat[0] > d) + 0.5 * np.mean(a[n].iat[0] == d)))
                cnt += 1
        print(f"  pairwise accuracy answer > decoy (documented, {cnt} windows): {np.mean(acc):.3f}")
        for subset, mask in (
            ("documented nplib", df.documented & df.nplib),
            ("documented nplib, novel < 0.70", df.documented & df.nplib & df.novel),
            ("np_holdout", ~df.nplib),
        ):
            out = []
            for w in WEIGHTS:
                rr = []
                for _, g in df[mask].groupby("qid"):
                    s = zs(g.score.to_numpy(float)) + w * zs(g[n].to_numpy(float))
                    order = np.argsort(-s, kind="stable")
                    isa = g.is_answer.to_numpy()[order]
                    hit = np.flatnonzero(isa)
                    rr.append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
                out.append(f"w={w}: {np.mean(rr):.3f}")
            print(
                f"  MRR@{args.top} re-sorted, {subset} (n={df[mask].qid.nunique()}): "
                + "  ".join(out)
            )
    print(f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
