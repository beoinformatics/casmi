"""Per-fragment correction of the physics bond weights from the fragment table (plan step 3c).

The bond weights are global per bond key. Per fragment key (cut site, loss, piece identity;
scripts/build_fragment_table.py) this measures how much more or less often the piece appears
than the bond weights predict, as observed over expected:

  O  observed appearances: "clean" = clean peaks; "any" = clean + shared-only, minus the chance
     rate measured at the +0.05 Da control offset
  E  expected appearances = n_spec * f(mean weight share), f = appearance rate as a function of
     the piece's share of the predicted weight, per polarity x depth, fitted on identity keys
  correction = (O + a * c_parent) / (E + a)        (gamma-Poisson posterior mean)

so a key without data keeps its parent's value (ultimately 1 = the global bond weight) and a
key with much data tends to O / E (user, 2026-11-21). The hierarchy (site -> loss -> identity)
is applied at scoring time (casmi.fragcorr). a per level (kind x polarity x depth) by method of
moments on keys with E >= 5: a = 1 / tau^2, tau^2 = var(O/E) - mean((O/E)/E) (Poisson noise
removed); computed on raw O/E, so it ignores the parent's share of the spread (a v1 shortcut).

Output: artifacts/models/fragcorr_v1/{keys.npy, o_clean, e_clean, o_any, e_any (.npy),
params.json}: keys with n_spec >= --min-spec, sorted.

  python scripts/build_fragment_correction.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

N_BINS = 40


def fit_curve(d: pd.DataFrame, obs: str) -> dict:
    """Appearance rate vs log10 mean weight share, per (pol, depth): binned, monotone."""
    out = {}
    for (pol, depth), g in d.groupby(["pol", "depth"]):
        lw = np.log10(np.maximum(g.w_share / g.n_spec, 1e-12))
        edges = np.unique(np.quantile(lw, np.linspace(0, 1, N_BINS + 1)))
        b = np.clip(np.searchsorted(edges, lw, side="right") - 1, 0, len(edges) - 2)
        o = np.bincount(b, weights=g[obs], minlength=len(edges) - 1)
        n = np.bincount(b, weights=g.n_spec, minlength=len(edges) - 1)
        x = np.bincount(b, weights=lw * g.n_spec, minlength=len(edges) - 1) / np.maximum(n, 1)
        rate = np.maximum.accumulate(np.maximum(o, 0.5) / np.maximum(n, 1))  # monotone in weight
        ok = n > 0
        out[f"{pol}|{int(depth)}"] = {"x": x[ok].tolist(), "rate": rate[ok].tolist()}
    return out


def expected(d: pd.DataFrame, curves: dict) -> np.ndarray:
    e = np.zeros(len(d))
    lw = np.log10(np.maximum(d.w_share / d.n_spec, 1e-12)).to_numpy()
    key = (d.pol + "|" + d.depth.astype(int).astype(str)).to_numpy()
    for k, c in curves.items():
        m = key == k
        e[m] = d.n_spec.to_numpy()[m] * np.interp(lw[m], c["x"], c["rate"])
    return e


def prior_strength(o: np.ndarray, e: np.ndarray) -> float:
    ok = e >= 5
    if ok.sum() < 50:
        return 10.0
    r = o[ok] / e[ok]
    tau2 = r.var() - (r / e[ok]).mean()
    return float(np.clip(1.0 / max(tau2, 1e-3), 0.5, 1000.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="artifacts/fragtable/fragments")
    ap.add_argument("--min-spec", type=int, default=3)
    ap.add_argument("--out", default="artifacts/models/fragcorr_v1")
    a = ap.parse_args()
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    d = con.execute(
        f"""SELECT key, kind, pol, depth, n_spec, n_clean, n_shared, n_ctl, w_share
            FROM read_parquet('{a.table}/part_*.parquet') WHERE n_spec >= {a.min_spec}"""
    ).df()
    print(f"{len(d)} keys with n_spec >= {a.min_spec}", flush=True)
    d["o_clean"] = d.n_clean.astype(float)
    d["o_any"] = np.maximum(d.n_clean + d.n_shared - d.n_ctl, 0.0).astype(float)
    ident = d[d.kind == "ident"]
    params = {"min_spec": a.min_spec, "curves": {}, "a": {}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = d.sort_values("key").reset_index(drop=True)
    np.save(out / "keys.npy", d.key.to_numpy(np.int64))
    for v in ("clean", "any"):
        curves = fit_curve(ident, f"o_{v}")
        e = expected(d, curves)
        o = d[f"o_{v}"].to_numpy()
        np.save(out / f"o_{v}.npy", o.astype(np.float32))
        np.save(out / f"e_{v}.npy", e.astype(np.float32))
        params["curves"][v] = curves
        params["a"][v] = {}
        for (kind, pol, depth), idx in d.groupby(["kind", "pol", "depth"]).indices.items():
            params["a"][v][f"{kind}|{pol}|{int(depth)}"] = prior_strength(o[idx], e[idx])
        r = o[e >= 20] / e[e >= 20]
        print(
            f"{v}: O/E over keys with E >= 20: median {np.median(r):.2f}, "
            f"p10 {np.quantile(r, 0.1):.2f}, p90 {np.quantile(r, 0.9):.2f}"
        )
        print("  prior strength a:", {k: round(x, 1) for k, x in params["a"][v].items()})
    (out / "params.json").write_text(json.dumps(params))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
