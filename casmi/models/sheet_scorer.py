"""SheetNet as a window rescore term (casmi.candidates.learned physics_rescore, cfg
``sheet_weight``): the top candidates of one molecule are scored together as a group
(candidate log-likelihood ratio over the union of their cells), so the scorer exposes
``score_many(smiles, specs)`` and ``physics_rescore`` calls it instead of per-candidate ``score``.

Sheets come from artifacts/sheets (the pool and train structures, keyed by InChIKey14);
candidates without one (analog-generated structures) get a sheet computed on the fly.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from casmi import chem
from casmi.models import featurize as feat
from casmi.models.sheetnet import (
    SheetStore,
    candidate_scores,
    candidate_scores_sum,
    group_cells,
    load_sheetnet,
)
from casmi.sheets import SheetConfig, sheet_from_smiles


class SheetScorer:
    wants_adducts = True  # physics_rescore sets self.adducts (query adduct strings)

    def __init__(self, model_path: str, sheets_dir: str = "artifacts/sheets", device: str = "",
                 instrument: str = "timstof",
                 barriers: str = "artifacts/models/physics_v1/bond_barriers"):  # fmt: skip
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = load_sheetnet(model_path, self.device)
        ck = {"args": self.net.ckpt_args}
        self.agg = "sum" if int((ck.get("args") or {}).get("set_k", 4)) == 1 else "mean"
        self.v3 = bool(getattr(self.net, "molecule_aware", False))
        self.bar = None
        if self.v3:
            from casmi.models.sheetnet3 import SheetStore3

            self.store = SheetStore3(sheets_dir)
            self._barriers = barriers  # loaded on the first on-the-fly sheet
        else:
            self.store = SheetStore(sheets_dir)
        self.adducts: list[str] = []
        self.instrument = feat.INSTRUMENTS.index(instrument)
        self.n_onthefly = 0
        self.last_each = None

    @lru_cache(maxsize=200_000)
    def _sheet_index(self, smiles: str) -> int:
        try:
            ik = chem.inchikey14(smiles)
        except Exception:  # noqa: BLE001
            ik = ""
        i = self.store.index.get(ik, -1)
        if i < 0:
            if self.v3:
                from rdkit import Chem

                from casmi.sheets import sheet3

                m = Chem.MolFromSmiles(smiles)
                if m is None:
                    return -1
                m.SetProp("_casmi_smiles", smiles)
                if self.bar is None:
                    from casmi.bondtable import BarrierTable

                    self.bar = BarrierTable(self._barriers)
                try:
                    s = sheet3(m, self.bar)
                except Exception:  # noqa: BLE001
                    s = None
                if s is None:
                    return -1
                i = self.store.add(ik or smiles, smiles, s)
            else:
                s = sheet_from_smiles(smiles, SheetConfig())
                if s is None:
                    return -1
                i = self.store.add(ik or smiles, s)
            self.n_onthefly += 1
        return i

    def _batch(self, specs) -> dict:
        k, p = len(specs), self.net.cfg.max_peaks
        out = {
            "peaks": np.zeros((1, k, p, 2), np.float32),
            "mask": np.zeros((1, k, p), bool),
            "smask": np.ones((1, k), bool),
            "adduct": np.zeros((1, k), np.int64),
            "mode": np.zeros((1, k), np.int64),
            "instrument": np.full((1, k), self.instrument, np.int64),
            "ce": np.full((1, k), -1.0, np.float32),
            "precursor_mz": np.zeros((1, k), np.float32),
        }
        for j, (mz, it, prec, sign, ce) in enumerate(specs):
            mz, it = np.asarray(mz, np.float32), np.asarray(it, np.float32)
            if len(it) and it.max() > 0:
                it = it / it.max()
            if len(mz) > p:
                keep = np.sort(np.argpartition(-it, p - 1)[:p])
                mz, it = mz[keep], it[keep]
            n = len(mz)
            out["peaks"][0, j, :n, 0], out["peaks"][0, j, :n, 1], out["mask"][0, j, :n] = (
                mz,
                it,
                True,
            )
            a = self.adducts[j] if j < len(self.adducts) else ""
            out["adduct"][0, j] = feat.ADDUCT_INDEX.get(a, feat.ADDUCT_INDEX["other"])
            out["mode"][0, j] = int(sign < 0)
            out["ce"][0, j] = float(ce) if ce is not None and np.isfinite(ce) else -1.0
            out["precursor_mz"][0, j] = float(prec)
        return {key: torch.as_tensor(v, device=self.device) for key, v in out.items()}

    def score_many_ik(self, iks: list[str], smiles: list[str], specs) -> np.ndarray:
        """As score_many, with the InChIKey14 known (no SMILES canonicalisation for table hits)."""
        idx = []
        for ik, s in zip(iks, smiles, strict=True):
            i = self.store.index.get(ik, -1)
            idx.append(i if i >= 0 else (self._sheet_index(s) if s else -1))
        return self._score_idx(idx, specs)

    def score_many(self, smiles: list[str], specs) -> np.ndarray:
        return self._score_idx([self._sheet_index(s) for s in smiles], specs)

    def _score_idx(self, idx: list[int], specs) -> np.ndarray:
        if self.v3:  # molecule-aware (table or on-the-fly sheets)
            from casmi.models.sheetnet3 import candidate_scores3_sum

            ok = [j for j, i in enumerate(idx) if i >= 0]
            out = np.full(len(idx), np.nan)
            if len(ok) >= 2:
                with torch.no_grad():
                    ctx = self.net.summarise_each(self._batch(specs))
                    sc = candidate_scores3_sum(self.net, ctx, self.store, [idx[j] for j in ok], self.device)
                out[ok] = sc.cpu().numpy()
            return out
        """Scores of the candidates as one group (NaN for a candidate without a sheet)."""
        ok = [j for j, i in enumerate(idx) if i >= 0]
        out = np.full(len(idx), np.nan)
        if len(ok) < 2:
            return out
        with torch.no_grad():
            b = self._batch(specs)
            gc = group_cells(self.store, [[idx[j] for j in ok]])
            if self.agg == "sum":
                sc = candidate_scores_sum(
                    self.net, self.net.summarise_each(b), self.store, gc, self.device
                )
            else:
                sc = candidate_scores(self.net, self.net.summarise(b), self.store, gc, self.device)[
                    0
                ]
            sc = sc.cpu().numpy()
        out[ok] = sc
        self.last_each = np.full(len(specs), np.nan)
        return out
