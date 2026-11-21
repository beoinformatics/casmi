"""Within-formula gate: physics scorer with fragment weights from the parent-aware appearance
network (casmi.models.fragapp, artifacts/models/fragapp_groups) instead of bond-weight products.

Per candidate: message passing once over the molecule, pooled features once for every fragment
row of the physics fragment table; per spectrum only the head runs (its context: polarity,
energy). Variants: base = today's scorer; app = predicted appearance probability as the
fragment weight; app_mix = sqrt(bond weight x probability). Queries with candidates above
--max-heavy heavy atoms are skipped. Report with scripts/hshift_bound_report.py --bound <out>.

  python scripts/fragapp_gate.py --workers 3
"""

from __future__ import annotations

import argparse
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from casmi.bondtable import energy_per_dof
from casmi.models.fragapp import FragAppearance, context, dense_masks, mol_graph
from casmi.physics import PhysicsScorer, cosine

_SC = _Q = _NET = None


def init(phys: str, queries: str, model: str) -> None:
    global _SC, _Q, _NET
    torch.set_num_threads(1)
    _SC = PhysicsScorer(
        f"{phys}/bond_barriers",
        bond_table=f"{phys}/bond_table_x.parquet",
        variants=f"{phys}/variants.json",
        cache_size=4,
    )
    with open(queries, "rb") as f:
        _Q = pickle.load(f)
    ck = torch.load(model, map_location="cpu", weights_only=False)
    _NET = FragAppearance()
    _NET.load_state_dict(ck["state"])
    _NET.eval()


def fragment_features(smiles: str, t):
    """(pooled features (K, 7d) without context, fragment sizes / n) or None."""
    g = mol_graph(smiles)
    if g is None:
        return None
    atoms, edges, bonds, adj = g
    n = atoms.shape[0]
    with torch.no_grad():
        h = _NET.atom_states(
            torch.from_numpy(atoms), torch.from_numpy(edges), torch.from_numpy(bonds)
        )
        k = len(t.keep)
        frag = np.zeros((1, k, n), np.float32)
        for r, j in enumerate(t.keep):
            frag[0, r, list(t.fr.atoms[j])] = 1
        fr = torch.from_numpy(frag)
        valid = torch.ones(1, n)
        A = torch.from_numpy(adj.astype(np.float32))[None]
        f, cut, across, out = dense_masks(fr, valid, A)
        hp = h[None]
        pooled = [torch.einsum("mrn,mnd->mrd", m, hp) for m in (f, cut, across, out)]
        cnt = [m.sum(2, keepdim=True).clamp(min=1) for m in (f, cut, across, out)]
        mol = h.mean(0, keepdim=True)[None].expand(-1, k, -1)
        mean_f = pooled[0] / cnt[0]
        feats = torch.cat(
            [
                mean_f,
                pooled[0] / 10.0,
                pooled[1] / cnt[1],
                pooled[2] / cnt[2],
                pooled[3] / cnt[3],
                mol,
                mean_f - mol,
            ],
            2,
        )[0]
    return feats, frag[0].sum(1) / n


def appearance(feats, frac, depth, positive: bool, x: float) -> np.ndarray:
    ctx = context(depth, np.full(len(depth), positive), np.full(len(depth), x), frac)
    with torch.no_grad():
        lg = _NET.head(torch.cat([feats, torch.from_numpy(ctx)], 1))[:, 0]
    return torch.sigmoid(lg).numpy().astype(float)


def one_query(job) -> list[dict]:
    qid, max_heavy = job
    spectra, cands = _Q[qid]
    mols = [Chem.MolFromSmiles(s) for _, s in cands]
    if any(m is not None and m.GetNumAtoms() > max_heavy for m in mols):
        return [{"qid": qid, "ik14": ik, "skipped": True} for ik, _ in cands]
    out = []
    for ik, smi in cands:
        row = {"qid": qid, "ik14": ik, "skipped": False}
        t = _SC.table(smi)
        ff = fragment_features(smi, t) if t is not None else None
        if t is None or ff is None:
            out.append(row)
            continue
        feats, frac = ff
        acc: dict[str, list] = {}
        for mz, it, prec, sign, ce in spectra:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz):
                continue
            x = energy_per_dof(ce, prec, t.n_all)
            w = _SC.weights(t, smi, x, sign, ce)
            p = appearance(feats, frac, t.depth, sign > 0, x)
            for name, wt in (("base", w), ("app", p), ("app_mix", np.sqrt(w * p))):
                s = cosine(mz, it, *_SC.variants.sticks(t, sign, wt, prec), prec)
                acc.setdefault(name, []).append(s)
        out.append(row | {k: float(np.mean(v)) for k, v in acc.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--model", default="artifacts/models/fragapp_groups/model.pt")
    ap.add_argument("--max-heavy", type=int, default=60)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/fragapp_gate.parquet")
    a = ap.parse_args()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.queries, a.model)) as pool:
        jobs = [(q, a.max_heavy) for q in todo]
        for n, res in enumerate(pool.imap_unordered(one_query, jobs), 1):
            rows += res
            if n % 25 == 0:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{n}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"done: {len(rows)} candidates, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
