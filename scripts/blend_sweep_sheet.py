"""Blend sweep on saved paired-gate scores (9 Dec): Dcut z + w * Tally z per query, and ensembles of
Tally models (z-mean). Within-formula MRR@25 (higher is better), gain vs Dcut with a 95 % bootstrap
interval. Weight chosen on np_tune; holdouts reported."""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from eval_sheetnet_paired import boot, z  # noqa: E402


def rr(scores, ans):
    """Expected reciprocal rank under random tie-breaking (rank fusions tie the answer with a rival
    in ~30 % of queries; eval_sheetnet_paired.rr counts ties in the answer's favour, 9 Dec)."""
    s = np.where(np.isfinite(scores), scores, -np.inf)
    a = int(np.flatnonzero(ans)[0])
    above, ties = int((s > s[a]).sum()), int((s == s[a]).sum()) - 1
    return float(np.mean([1.0 / r if r <= 25 else 0.0 for r in range(above + 1, above + ties + 2)]))

D = "artifacts/models/sheetnet_tl2"
S = {n: pd.read_parquet(f"{D}/side_{n}_scores.parquet") for n in ("tl2best", "tl", "r3b")}
base = S["tl2best"][["qid", "split", "ik14", "dcut", "is_answer"]].copy()
for n, d in S.items():
    base[n] = d.set_index(["qid", "ik14"]).loc[list(zip(base.qid, base.ik14))].sheet.to_numpy()


def evaluate(score_fn):
    out = []
    for q, g in base.groupby("qid", sort=False):
        isa = g.is_answer.to_numpy()
        out.append((g.split.iloc[0], rr(g.dcut.to_numpy(float), isa), rr(score_fn(g), isa)))
    return pd.DataFrame(out, columns=["split", "dcut", "x"])


def line(name, d):
    parts = []
    for sp, h in [("np_tune", d[d.split == "np_tune"]), ("np_holdout", d[d.split == "np_holdout"]),
                  ("nplib", d[d.split == "nplib_holdout"]), ("holdouts", d[d.split != "np_tune"])]:
        diff = (h.x - h.dcut).to_numpy()
        lo, hi = boot(diff)
        parts.append(f"{sp} {diff.mean():+.3f} [{lo:+.3f}..{hi:+.3f}]")
    print(f"{name:28s} | " + " | ".join(parts), flush=True)


for w in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
    line(f"Dcut + {w} x TL2best", evaluate(lambda g, w=w: z(g.dcut) + w * z(g.tl2best)))
line("Dcut + 1 x TL (037f)", evaluate(lambda g: z(g.dcut) + z(g.tl)))
line("Dcut + 1 x r3b (037e)", evaluate(lambda g: z(g.dcut) + z(g.r3b)))
for w in (1.0, 1.5):
    line(f"Dcut + {w} x mean(TL2,r3b)", evaluate(lambda g, w=w: z(g.dcut) + w * z(z(g.tl2best) + z(g.r3b))))
    line(f"Dcut + {w} x mean(TL2,TL)", evaluate(lambda g, w=w: z(g.dcut) + w * z(z(g.tl2best) + z(g.tl))))
    line(f"Dcut + {w} x mean(all 3)", evaluate(lambda g, w=w: z(g.dcut) + w * z(z(g.tl2best) + z(g.tl) + z(g.r3b))))
