"""Formula given, rank its isomers by the largest k measured peaks only (user, 2026-11-24).
Learned Physics w256 predictions from the gate's stored peak pairs; within-formula MRR.

  pos   sum_i q_i log p_i over the top k peaks, q renormalised over them, p = predicted share
        of the whole spectrum (rewards putting intensity at those positions)
  rel   p renormalised over the top k as well (relative sizes only, positions not rewarded)
"""
import glob, pickle, numpy as np, pandas as pd
EPS = 1e-3
ans = pd.read_parquet("artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"])
g = pd.read_parquet("build/gate_w256s.parquet", columns=["qid", "ik14", "skipped", "curve_ll"])
g = g[~g.skipped.astype(bool)].merge(ans, on=["qid", "ik14"])
K = [1, 2, 3, 5, 10, 1000]  # 1000 = all peaks (today's score)
rows = []
for f in sorted(glob.glob("artifacts/cmp/pairs_w256/*.pkl")):
    qid = f.split("/")[-1][:-4]
    q = g[g.qid == qid]
    if not q.is_answer.any(): continue
    P = pickle.load(open(f, "rb"))["pairs"]
    cands = [ik for ik in q.ik14 if ik in P]
    truth = q[q.is_answer].ik14.iloc[0]
    if truth not in cands: continue
    sc = {}
    for ik in cands:
        s = {}
        for o, p in P[ik]:
            m = o > 0
            if not m.any(): continue
            ob = o[m]; pp = p[m] / p.sum() if p.sum() > 0 else np.zeros(m.sum())
            order = np.argsort(-ob)
            for k in K:
                i = order[:k]; qq = ob[i] / ob[i].sum()
                s.setdefault(("pos", k), []).append((qq * np.log(np.maximum(pp[i], EPS))).sum())
                pr = pp[i] / pp[i].sum() if pp[i].sum() > 0 else np.full(len(i), 1 / len(i))
                s.setdefault(("rel", k), []).append((qq * np.log(np.maximum(pr, EPS))).sum())
        sc[ik] = {key: np.mean(v) for key, v in s.items()}
    rec = {"qid": qid, "split": q.split.iloc[0], "n": len(cands)}
    for key in sc[truth]:
        t = sc[truth][key]
        gt = sum(sc[ik][key] > t + 1e-12 for ik in cands if ik != truth)
        eq = sum(abs(sc[ik][key] - t) <= 1e-12 for ik in cands if ik != truth)
        rec[f"{key[0]}{key[1]}"] = np.mean(1 / np.arange(gt + 1, gt + eq + 2))  # ties: random order
    rows.append(rec)
x = pd.DataFrame(rows)
cols = [c for c in x.columns if c not in ("qid", "split", "n")]
print(f"{len(x)} queries, median {x.n.median():.0f} isomers; within-formula MRR (0-1, higher is better)")
print("random:", round((x.n.map(lambda n: np.mean(1 / np.arange(1, n + 1)))).mean(), 3))
t = pd.concat([x[cols].mean().rename("all")] + [v[cols].mean().rename(n) for n, v in x.groupby("split")], axis=1)
print(t.round(3).to_string())
