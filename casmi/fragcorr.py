"""Per-fragment correction of the physics bond weights (scripts/build_fragment_correction.py).

weight = bond weight x correction^beta, with the correction shrunk along cut site -> loss ->
piece identity: c_site = geometric mean over the piece's cut sites of (O + a) / (E + a);
c_loss = (O + a c_site) / (E + a) if the loss key is known, else c_site; c = (O + a c_loss) /
(E + a) if the identity is known, else c_loss. Keys without data keep their parent's value, so a
piece nobody has seen keeps its global bond weight (correction 1).

Keys are those of the fragment table (casmi.fragtable: polarity, depth = the identity's smallest
depth in the molecule, string, kind).
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from casmi.fragtable import context_keys, identities, key_hash
from casmi.physics import FragTable


class FragmentCorrection:
    def __init__(self, path: str, variant: str = "any", cache_size: int = 64):
        p = Path(path)
        self.keys = np.load(p / "keys.npy", mmap_mode="r")
        self.o = np.load(p / f"o_{variant}.npy", mmap_mode="r")
        self.e = np.load(p / f"e_{variant}.npy", mmap_mode="r")
        self.a = json.loads((p / "params.json").read_text())["a"][variant]
        self.variant = variant
        self._cache: OrderedDict = OrderedDict()
        self._ctx: OrderedDict = OrderedDict()
        self.cache_size = cache_size

    def _lookup(self, hashes: np.ndarray):
        """(found, O, E) per key hash."""
        h = np.asarray(hashes, np.int64)
        if not len(h):
            z = np.zeros(0)
            return z.astype(bool), z, z
        i = np.minimum(np.searchsorted(self.keys, h), len(self.keys) - 1)
        found = self.keys[i] == h
        return found, np.where(found, self.o[i], 0.0), np.where(found, self.e[i], 0.0)

    def _context(self, t: FragTable, smiles: str):
        """Per identity: names, depth, loss string, site strings; per row: identity index."""
        if smiles in self._ctx:
            self._ctx.move_to_end(smiles)
            return self._ctx[smiles]
        names, lid = np.unique(identities(t), return_inverse=True)
        depth = np.full(len(names), 99)
        np.minimum.at(depth, lid, t.depth)
        loss_r, site_r, _ = context_keys(t)
        first = np.unique(lid, return_index=True)[1]
        out = (names, lid, depth, [loss_r[f] for f in first], [site_r[f] for f in first])
        self._ctx[smiles] = out
        if len(self._ctx) > self.cache_size:
            self._ctx.popitem(last=False)
        return out

    def factors(self, t: FragTable, smiles: str, positive: bool) -> np.ndarray:
        """(K,) correction per fragment row of ``t``."""
        key = (smiles, positive, len(t.mass))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        pol = "+" if positive else "-"
        names, lid, depth, loss, sites = self._context(t, smiles)
        n = len(names)
        # cut sites: geometric mean of the shrunk site corrections (parent 1)
        flat = [(j, s) for j in range(n) for s in sites[j]]
        log_site = np.zeros(n)
        cnt = np.zeros(n)
        if flat:
            sj = np.array([j for j, _ in flat])
            hs = [key_hash(pol, int(depth[j]), s, "site") for j, s in flat]
            f, o, e = self._lookup(hs)
            av = np.array([self.a.get(f"site|{pol}|{min(int(depth[j]), 2)}", 1.0) for j in sj])
            c = np.where(f, (o + av) / (e + av), 1.0)
            np.add.at(log_site, sj, np.log(np.maximum(c, 1e-6)))
            np.add.at(cnt, sj, 1)
        c_site = np.exp(log_site / np.maximum(cnt, 1))
        # loss, shrunk towards the site correction
        has_l = np.array([bool(x) for x in loss])
        c_loss = c_site.copy()
        if has_l.any():
            jl = np.flatnonzero(has_l)
            f, o, e = self._lookup([key_hash(pol, int(depth[j]), loss[j], "loss") for j in jl])
            av = np.array([self.a.get(f"loss|{pol}|{min(int(depth[j]), 2)}", 1.0) for j in jl])
            c_loss[jl] = np.where(f, (o + av * c_site[jl]) / (e + av), c_site[jl])
        # identity, shrunk towards the loss correction
        f, o, e = self._lookup([key_hash(pol, int(depth[j]), names[j]) for j in range(n)])
        av = np.array([self.a.get(f"ident|{pol}|{min(int(depth[j]), 2)}", 1.0) for j in range(n)])
        c_id = np.where(f, (o + av * c_loss) / (e + av), c_loss)
        out = c_id[lid]
        self._cache[key] = out
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return out

    def coverage(self, t: FragTable, smiles: str, positive: bool) -> dict:
        """Share of fragment rows whose identity / loss / any cut site has data (step 2)."""
        pol = "+" if positive else "-"
        names, lid, depth, loss, sites = self._context(t, smiles)
        n = len(names)
        fi, _, _ = self._lookup([key_hash(pol, int(depth[j]), names[j]) for j in range(n)])
        fl = np.zeros(n, bool)
        jl = [j for j in range(n) if loss[j]]
        if jl:
            fl[jl] = self._lookup([key_hash(pol, int(depth[j]), loss[j], "loss") for j in jl])[0]
        fs = np.array(
            [
                any(self._lookup([key_hash(pol, int(depth[j]), s, "site") for s in sites[j]])[0])
                if sites[j]
                else False
                for j in range(n)
            ]
        )
        return {"ident": fi[lid], "loss": fl[lid], "site": fs[lid]}
