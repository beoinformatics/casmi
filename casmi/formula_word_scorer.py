"""Formula-word model as a rescore term of the learned ranker (``score(smiles, spectra)``, the
casmi.physics.PhysicsScorer interface), so it drops into
casmi.candidates.learned.LearnedRanker.physics_rescore like Learned Physics.

Same computation as the formula-word gate (scripts/formulaword_gate.py ``score``): for each
high-resolution spectrum, peaks in [LOW, precursor - 0.5) with linear intensity shares
(the library stores sqrt intensities), top 64 by share; the adduct is inferred from the
precursor and the candidate's mass; the score is the mean spectrum log-likelihood over the
spectra. The test set is all timsTOF, so the instrument family defaults to that.
"""

from __future__ import annotations

import numpy as np

MAX_PEAKS = 64


class FormulaWordScorer:
    def __init__(
        self,
        model: str,
        instrument: str = "timstof",
        max_words: int = 1024,
        threads: int = 0,
    ):
        import torch

        from casmi.models.featurize import INSTRUMENTS
        from casmi.models.formulaword import WordConfig, WordModel

        ck = torch.load(model, map_location="cpu", weights_only=False)
        self.model = WordModel(WordConfig(**ck.get("cfg", {})))
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        if threads:
            torch.set_num_threads(threads)
        fam = instrument if instrument in INSTRUMENTS else "other"
        self.code = INSTRUMENTS.index(fam)
        self.max_words = max_words

    def score(self, smiles: str, spectra, depth: int | None = None) -> float:
        import torch
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula

        from casmi.chem import adduct_from_mass
        from casmi.formula_words import LOW
        from casmi.io import low_precision
        from casmi.models.formulaword import collate, spectrum_example, spectrum_ll
        from casmi.models.fragapp import mol_graph

        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return np.nan
        g = mol_graph(smiles)
        if g is None:
            return np.nan
        mw, f = Descriptors.ExactMolWt(m), CalcMolFormula(m)
        items, idx = [], []
        self.last_each = np.full(len(spectra), np.nan)  # per-spectrum scores
        for j, (mz, it, prec, sign, ce) in enumerate(spectra):
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz) or low_precision(mz):
                continue
            ad = adduct_from_mass(prec, mw)
            ok = (mz >= LOW) & (mz < prec - 0.5) & (it > 0)
            if ad is None or not ok.any():
                continue
            w = it[ok] ** 2
            w = w / w.sum()
            top = np.argsort(-w, kind="stable")[:MAX_PEAKS]
            ex = spectrum_example(
                smiles, f, mz[ok][top], w[top], float(prec), ad, float(ce), self.code,
                sign > 0, self.max_words, graph=g, curve=self.model.cfg.curve,
            )  # fmt: skip
            if ex is not None:
                items.append(ex)
                idx.append(j)
        if not items:
            return np.nan
        with torch.no_grad():
            ll = spectrum_ll(self.model, collate(items)).cpu().numpy()
        self.last_each[idx] = ll
        return float(ll.mean())
