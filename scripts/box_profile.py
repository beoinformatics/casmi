"""Box-profile library score (user idea 2026-11-27): a compound's reference spectra -> one profile
with, per m/z bin, the presence share and the intensity spread across references; the query's
spectra -> the same. Compared per bin instead of best-of-N cosines:

  explained   sum over shared bins of min(median query, median reference) intensity
  missing     reference bins present in >= 80 % of references but in no query spectrum
              (robust fragment absent: negative evidence)
  unexplained query bins never seen in any reference
  box score   (explained - a * missing - b * unexplained) / mean total intensity
  consensus   cosine of the two median profiles (zeros where absent)

References are the cached ones (same polarity as the query spectrum; up to 64 per structure),
restricted to the query spectrum's adduct when any match. Queries are rebuilt exactly as the cache
run built them (evaluate.build_queries + the seeded test-like subset). Bins: 0.02 Da.
Metric: answer's rank among structures with references (c1), top-1 / MRR (higher better), vs
today's mean-of-best cosine from the cache.

    python scripts/box_profile.py
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import evaluate as E  # noqa: E402

from casmi import splits  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402

BIN = 0.02
COMPARABLE = "--comparable" in sys.argv
QCE = None


def query_rows(qids: set[str]) -> dict[str, tuple[np.ndarray, list[str]]]:
    rows = splits.load_rows("data/raw/train.parquet", "artifacts/train_ik14.parquet")
    assign = pd.read_parquet("artifacts/splits/row_assign.parquet")
    struct = pd.read_parquet("artifacts/splits/structures.parquet")
    sizes = np.repeat(np.arange(1, 10), E.TEST_SPECTRA_COUNTS)
    out = {}
    for q in E.build_queries(rows, assign, struct):
        if q.qid not in qids:
            continue
        r, ad = q.rows, list(q.adducts)
        rng = np.random.default_rng(int(hashlib.sha1(q.qid.encode()).hexdigest()[:8], 16))
        k = int(rng.choice(sizes))
        if len(r) > k:
            keep = np.sort(rng.choice(len(r), size=k, replace=False))
            r, ad = r[keep], [ad[i] for i in keep]
        out[q.qid] = (r, ad)
    return out


def profile(spectra: list) -> tuple[dict, int]:
    """-> {bin: (presence count, list of intensities)}, number of spectra."""
    prof: dict = {}
    for mz, it in spectra:
        if not len(mz):
            continue
        it = np.asarray(it, float) / max(float(np.max(it)), 1e-12)
        b = np.round(np.asarray(mz, float) / BIN).astype(np.int64)
        s = pd.Series(it).groupby(b).max()
        for k, v in s.items():
            c = prof.setdefault(k, [0, []])
            c[0] += 1
            c[1].append(v)
    return prof, len(spectra)


def compare(pq_, nq, pr, nr, a=1.0, b=1.0) -> tuple[float, float]:
    if nq == 0 or nr == 0:
        return np.nan, np.nan
    keys = set(pq_) | set(pr)
    mq = {k: np.sum(pq_[k][1]) / nq for k in pq_}  # mean incl. absent spectra (= median-like)
    mr = {k: np.sum(pr[k][1]) / nr for k in pr}
    expl = sum(min(mq[k], mr[k]) for k in keys if k in mq and k in mr)
    miss = sum(mr[k] for k in pr if pr[k][0] / nr >= 0.8 and k not in pq_)
    unex = sum(mq[k] for k in pq_ if k not in pr)
    norm = (sum(mq.values()) + sum(mr.values())) / 2
    box = (expl - a * miss - b * unex) / max(norm, 1e-12)
    vq = np.array([mq.get(k, 0.0) for k in keys])
    vr = np.array([mr.get(k, 0.0) for k in keys])
    cons = float(vq @ vr / max(np.linalg.norm(vq) * np.linalg.norm(vr), 1e-12))
    return box, cons


def main() -> None:
    lib_c = pd.read_parquet("artifacts/cache/c1_026r_lib.parquet")
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    answers = w[w.is_answer].groupby("qid").ik14.apply(set).to_dict()
    qr = query_rows(set(lib_c.qid))
    global QCE
    from casmi.candidates.learned import ce_instrument_columns

    QCE = np.asarray(ce_instrument_columns("data/raw/train.parquet")[0], float)
    ext = ["artifacts/library_ext_massbank", "artifacts/library_ext_gnps"]
    lib = SpectralLibrary("artifacts/library", ext)
    rows = []
    n_fb = [0, 0]
    for n, (q, g) in enumerate(lib_c.groupby("qid", sort=False)):
        if q not in qr or not answers.get(q):
            continue
        qrows, qad = qr[q]
        sc = {}
        for k, gk in g.groupby("ik14"):
            boxes, conss = [], []
            for j, gj in gk.groupby("spec"):
                if j >= len(qrows):
                    continue
                refs = gj[gj.adduct == qad[j]] if (gj.adduct == qad[j]).any() else gj
                if COMPARABLE:  # same adduct and |dCE| <= 15 (both known), else today's cosine
                    qce = QCE[int(qrows[j])]
                    near = (gj.ce - qce).abs() <= 15
                    ok = (gj.adduct == qad[j]) & (gj.ce > 0) & (qce > 0) & near
                    if ok.sum() < 2:
                        boxes.append(np.nan)
                        conss.append(np.nan)
                        continue
                    refs = gj[ok]
                pr, nr = profile([lib.spectrum(int(x)) for x in refs.lib_row.unique()])
                pq_, nq = profile([lib.spectrum(int(qrows[j]))])
                bx, cs = compare(pq_, nq, pr, nr)
                boxes.append(bx)
                conss.append(cs)
            best = gk.groupby("spec").cos.max().mean()
            bx = np.nanmean(boxes) if np.isfinite(boxes).any() else np.nan
            cs = np.nanmean(conss) if np.isfinite(conss).any() else np.nan
            if COMPARABLE:  # fall back to today's score where too few comparable references
                n_fb[0] += int(not np.isfinite(bx))
                n_fb[1] += 1
                bx = bx if np.isfinite(bx) else best - 1.0  # below every box score of a match
                cs = cs if np.isfinite(cs) else best
            sc[k] = (best, bx, cs)
        s = pd.DataFrame(sc, index=["today: mean best cosine", "box score", "consensus cosine"]).T
        ans = [k for k in s.index if k in answers[q]]
        if not ans:
            continue
        for v in s.columns:
            x = s[v].fillna(-9)
            r = 1 + int((x > x[ans].max()).sum())
            rows.append({"split": g.split.iloc[0], "v": v, "r": r})
        if (n + 1) % 50 == 0:
            print(f"  {n + 1} queries", flush=True)
    d = pd.DataFrame(rows)
    d["top1"], d["mrr"] = d.r == 1, np.where(d.r <= 25, 1 / d.r, 0)
    print("answer's rank among structures with references (c1); higher better")
    if COMPARABLE:
        print(f"comparable-reference profiles: {n_fb[1] - n_fb[0]} of {n_fb[1]} candidate scores "
              "(rest fall back to today's cosine)")  # fmt: skip
    agg = d.groupby(["split", "v"]).agg(n=("r", "size"), top1=("top1", "mean"), mrr=("mrr", "mean"))
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
