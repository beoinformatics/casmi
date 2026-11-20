"""Fit a cleavage barrier per bond key from rates vs energy per degree of freedom.

Model (RRK / Boltzmann, user idea 2026-11-20): a bond of key b breaks with rate
k_b(x) = A exp(-E_b / x), x = centre-of-mass collision energy per vibrational mode (meV,
casmi.bondtable.energy_per_dof), so within the observation window

    P_obs(x) = c + (s_b - c) (1 - exp(-A exp(-E_b / x)))

c: chance-match floor (global per kind), s_b: plateau (charge retention / detection), A global
per kind. E_b is in x units (meV per mode, up to the unknown share of the collision energy that
becomes internal energy). Hierarchical: L0 keys fitted freely, L1 / L2 keys with Gaussian priors
centred on their parent (log E_b sd 0.5, logit s_b sd 0.7). Binomial likelihood over the x bins
of artifacts/cleave/bond_table_x.parquet (bin -1 = unknown CE ignored). Grid search per key.

    python scripts/fit_bond_barriers.py
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from casmi.bondtable import X_EDGES

E_GRID = np.exp(np.linspace(np.log(0.5), np.log(400), 90))
S_GRID = np.linspace(0.02, 0.95, 48)
LOGIT = np.log(S_GRID / (1 - S_GRID))
SD_LOG_E, SD_LOGIT_S = 0.5, 0.7


def bin_centres() -> np.ndarray:
    e = np.array([1.0, *X_EDGES, 95.0])
    return np.sqrt(e[:-1] * e[1:])  # geometric centre of bins 0 .. len(X_EDGES)


def parent_key(key: str) -> str:
    """L2 -> L1 (drop the neighbour lists) or L1 -> L0 (element only), sides re-sorted."""
    head, sides = key.split(":", 1)
    a, b = sides.split("|")
    if "(" in key:
        a, b = a.split("(")[0], b.split("(")[0]
    else:
        a, b = (re.match(r"[A-Z][a-z]?", s).group(0) for s in (a, b))
    a, b = sorted([a, b])
    return f"{head}:{a}|{b}"


def p_obs(x, e, s, c, log_a):
    """P_obs on broadcastable E, s, x."""
    return c + (s - c) * (1 - np.exp(-np.exp(log_a - e / x)))


def loglik_grid(n, k, x, c, log_a):
    p = p_obs(x[None, None, :], E_GRID[:, None, None], S_GRID[None, :, None], c, log_a)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return (k * np.log(p) + (n - k) * np.log1p(-p)).sum(-1)  # (E, s)


def fit_kind(t: pd.DataFrame, x: np.ndarray):
    nb = len(x)
    mats = {}
    for (lv, key), h in t.groupby(["level", "key"]):
        n, k = np.zeros(nb), np.zeros(nb)
        np.add.at(n, h.x_bin.to_numpy(), h.n.to_numpy())
        np.add.at(k, h.x_bin.to_numpy(), h.k.to_numpy())
        mats[(lv, key)] = (n, k)
    l0 = [v for (lv, _), v in mats.items() if lv == "L0"]
    best = None
    for c in (0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08):
        for log_a in np.linspace(-4, 8, 25):
            ll = sum(loglik_grid(n, k, x, c, log_a).max() for n, k in l0)
            if best is None or ll > best[0]:
                best = (ll, c, float(log_a))
    _, c, log_a = best
    fits = {}
    for lv, plv in (("L0", None), ("L1", "L0"), ("L2", "L1")):
        for (lv2, key), (n, k) in mats.items():
            if lv2 != lv:
                continue
            ll = loglik_grid(n, k, x, c, log_a)
            par = fits.get((plv, parent_key(key))) if plv else None
            if par is not None:
                ll = (
                    ll
                    - 0.5 * ((np.log(E_GRID)[:, None] - np.log(par["E"])) / SD_LOG_E) ** 2
                    - 0.5 * ((LOGIT[None, :] - np.log(par["s"] / (1 - par["s"]))) / SD_LOGIT_S) ** 2
                )
            i, j = np.unravel_index(np.argmax(ll), ll.shape)
            fits[(lv, key)] = {"E": float(E_GRID[i]), "s": float(S_GRID[j]), "n": int(n.sum())}
    return {"c": c, "log_a": log_a}, fits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="artifacts/cleave/bond_table_x.parquet")
    ap.add_argument("--out", default="artifacts/cleave/bond_barriers")
    args = ap.parse_args()
    t = pd.read_parquet(args.table)
    t = t[t.x_bin >= 0]
    x = bin_centres()
    res, glob = [], {}
    for kind, tk in t.groupby("kind"):
        g, fits = fit_kind(tk, x)
        glob[kind] = g
        res += [{"kind": kind, "level": lv, "key": key, **v} for (lv, key), v in fits.items()]
        print(f"{kind}: chance floor c = {g['c']}, log A = {g['log_a']:.2f}", flush=True)
    r = pd.DataFrame(res)
    r.to_parquet(args.out + ".parquet", index=False)
    with open(args.out + ".json", "w") as f:
        json.dump(glob, f)
    show = r[r.level == "L0"].sort_values("n", ascending=False).groupby("kind").head(12)
    print(show.round(3).to_string(index=False))
    # fit quality on the big L0 keys: observed vs fitted rate per x bin
    for kind, key in (("bridge", "1:C|N"), ("bridge", "1:C|C"), ("ring", "ar:C|C")):
        h = t[(t.kind == kind) & (t.level == "L0") & (t.key == key)].groupby("x_bin")[["n", "k"]]
        h = h.sum()
        f = r[(r.kind == kind) & (r.level == "L0") & (r.key == key)].iloc[0]
        fit = p_obs(x[h.index], f.E, f.s, glob[kind]["c"], glob[kind]["log_a"])
        print(f"{kind} {key}: obs", np.round(h.k / h.n, 3).tolist(), "\n   fit", fit.round(3))


if __name__ == "__main__":
    main()
