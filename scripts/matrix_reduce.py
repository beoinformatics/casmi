"""Learned reduction of the query x reference score matrix (user, 2026-11-27).

For a query with n_q spectra and a candidate with n_c library spectra, the cache holds the
n_q x n_c cosine matrix; each cell carries both adducts and both collision energies. Today's rule:
max over the candidate's references, mean over query spectra. Here: cell logit = small linear
model on (cosine, cosine^2, same adduct, dCE bins, reference CE unknown, reference from an
extension library, reference from enveda-180 timsTOF), candidate score = log-sum-exp over its
cells + a learned term in log(number of cells) (best-of-N correction); trained listwise over the
query's candidates with references. Fitted on one split, scored on the other.

Conditions (from the c1 cache):
  c1         all of the answer's references (validation: many per compound)
  c1 sparse  the answer keeps k random references, k in 1..3 (closer to the hidden test)
Metric: rank-1 share / MRR@25 of the answer among structures with references (0-1, higher better).

    python scripts/matrix_reduce.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def cell_features(L: pd.DataFrame) -> np.ndarray:
    d = np.where((L.q_ce > 0) & (L.ref_ce > 0), (L.q_ce - L.ref_ce).abs(), np.nan)
    known = np.isfinite(d)
    c = L.score.to_numpy(float)
    return np.column_stack([
        c, c**2, (L.q_adduct == L.ref_adduct).to_numpy(float),
        known & (d <= 10), known & (d > 10) & (d <= 25), known & (d > 25), ~known,
        L.extra.to_numpy(float) if "extra" in L else np.zeros(len(L)),
        (L.ref_src == "enveda-180").to_numpy(float),
        c * (L.q_adduct == L.ref_adduct).to_numpy(float),
    ]).astype(np.float32)  # fmt: skip


def queries(L: pd.DataFrame):
    """-> list of (split, qid, cell features, cell -> candidate index, answer mask, n cells)."""
    out = []
    for (sp, q), g in L.groupby(["split", "qid"], sort=False):
        cand, idx = np.unique(g.ik14.to_numpy(), return_inverse=True)
        ans = np.zeros(len(cand), bool)
        ans[np.unique(idx[g.is_answer.to_numpy(bool)])] = True
        if not ans.any() or len(cand) < 2:
            continue
        out.append((sp, q, cell_features(g), idx, ans, np.bincount(idx), g))
    return out


class Reducer(torch.nn.Module):
    def __init__(self, nf: int):
        super().__init__()
        self.cell = torch.nn.Linear(nf, 1)
        self.n_w = torch.nn.Parameter(torch.zeros(1))

    use_n = True

    def forward(self, x, idx, n):
        logit = self.cell(x).squeeze(-1)
        m = torch.full((len(n),), -1e9).scatter_reduce(0, idx, logit, "amax")
        lse = m + torch.log(torch.zeros(len(n)).index_add(0, idx, torch.exp(logit - m[idx])))
        return lse + (self.n_w * torch.log(n.float()) if self.use_n else 0.0)


def fit(train, epochs=200):
    torch.manual_seed(0)
    net = Reducer(train[0][2].shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    T = [(torch.tensor(x), torch.tensor(i), torch.tensor(n), torch.tensor(a)) for _, _, x, i, a, n, _ in train]
    for _ in range(epochs):
        opt.zero_grad()
        loss = sum(-torch.log_softmax(net(x, i, n), 0)[a].logsumexp(0) for x, i, n, a in T) / len(T)
        loss.backward()
        opt.step()
    return net


def rank(score: np.ndarray, ans: np.ndarray) -> int:
    return 1 + int((score[~ans] > score[ans].max()).sum())


def today(g: pd.DataFrame, cand: np.ndarray) -> np.ndarray:
    s = g.groupby(["ik14", "spec"]).score.max().unstack().mean(axis=1)
    return s.reindex(cand).to_numpy(float)


def sparsify(L: pd.DataFrame, rng, answer_only: bool = False) -> pd.DataFrame:
    """Each structure (or only the answer: leaky, the count then marks the answer) keeps
    1-3 random references."""
    keep = np.ones(len(L), bool)
    sel = L[L.is_answer.to_numpy(bool)] if answer_only else L
    for _, g in sel.groupby(["qid", "ik14"]):
        refs = g.lib_row.unique()
        k = int(rng.integers(1, 4))
        if len(refs) > k:
            drop = set(refs) - set(rng.choice(refs, k, replace=False))
            keep[g.index[g.lib_row.isin(drop)]] = False
    return L[keep]


def main() -> None:
    t = pd.read_parquet("artifacts/cache/c1_026r_long.parquet")
    L = t[t.source == "library"].reset_index(drop=True)
    rng = np.random.default_rng(0)
    res = []
    for cond, data in (("c1", L), ("c1 sparse, every structure keeps 1-3 refs", sparsify(L, rng))):
        qs = queries(data.reset_index(drop=True))
        for test_split in ("np_holdout", "nplib_holdout"):
            tr = [q for q in qs if q[0] != test_split]
            te = [q for q in qs if q[0] == test_split]
            net = fit(tr)
            Reducer.use_n = False
            net0 = fit(tr)
            Reducer.use_n = True
            with torch.no_grad():
                for sp, q, x, i, a, n, g in te:
                    cand = np.unique(g.ik14.to_numpy())
                    args = (torch.tensor(x), torch.tensor(i), torch.tensor(n))
                    s_l = net(*args).numpy()
                    Reducer.use_n = False
                    s_0 = net0(*args).numpy()
                    Reducer.use_n = True
                    for name, s in (("today: max, then mean", today(g, cand)),
                                    ("learned, with count term", s_l),
                                    ("learned, no count term", s_0)):  # fmt: skip
                        r = rank(np.nan_to_num(s, nan=-1e9), a)
                        res.append({"cond": cond, "split": sp, "v": name, "r": r})
            w = net.cell.weight.detach().numpy().ravel().round(2)
            print(f"{cond} | fitted on the other split, tested on {test_split}: cell weights {w}, "
                  f"log(n cells) weight {net.n_w.item():+.2f}")  # fmt: skip
    d = pd.DataFrame(res)
    d["top1"], d["mrr"] = d.r == 1, np.where(d.r <= 25, 1 / d.r, 0)
    print("\nrank-1 / MRR@25 among structures with references (higher better)")
    print(d.groupby(["cond", "split", "v"], sort=False).agg(n=("r", "size"), top1=("top1", "mean"),
          mrr=("mrr", "mean")).round(3).to_string())  # fmt: skip


if __name__ == "__main__":
    main()
