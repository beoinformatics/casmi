"""Learned Physics: synthetic spectra from the curve + comb network (casmi.models.fragapp) and
the physics score built on them, for the gate, the gallery and the Kaggle pipeline.

Score (2026-11-22 gate, best variant): mean over a query's spectra of the log-likelihood of the
observed intensity shares under the candidate's synthetic spectrum (casmi.similarity).
"""

from __future__ import annotations

import numpy as np

# ion-carrier labels for annotations (casmi.fragtable.CARRIERS offsets, rounded)
CARRIER_NAMES = {1.007: "+H", -1.007: "-H", 22.989: "+Na", 38.963: "+K", 34.969: "+Cl"}

ION_KEEPING_ADDUCTS = ("[M+Na]+", "[M+K]+", "[M+Cl]-")  # fragments may keep the ion
COMB_PRIOR = None  # ablation (curve_gate --comb-prior): this H-shift pattern for every fragment


def curve_spectrum(
    net,
    smiles: str,
    t,
    sign: float,
    prec: float,
    x: float,
    adduct=None,
    instrument=None,
    provenance: bool = False,
):
    """Synthetic spectrum from the curve + comb model: fragment shares from the breakdown curves
    at energy per mode ``x`` (one budget with the 'unexplained' slot), split over H shifts by the
    comb head and over isotopes by the fragment's formula. Adduct models (carrier head) also get
    ``adduct`` and split each share over its ion carriers (casmi.fragtable.CARRIERS): the proton
    and, for Na+/K+/Cl-, the retained ion; other models ignore the adduct (protonated ions)."""
    import torch

    from casmi.formula import M_H, M_PROTON
    from casmi.fragtable import CARRIERS
    from casmi.models.fragapp import (
        ADDUCT_CODE,
        INST_CODE,
        N_INST,
        adduct_onehot,
        context,
        mol_graph,
        readout_adduct_dense,
        readout_comb_v2_dense,
        readout_curve_comb_dense,
    )
    from casmi.physics import D13C, KS

    g = mol_graph(smiles)
    atoms, edges, bonds, adj = g
    n = atoms.shape[0]
    k = len(t.keep)
    frag = np.zeros((1, k, n), np.float32)
    for r, j in enumerate(t.keep):
        frag[0, r, list(t.fr.atoms[j])] = 1
    known = bool(np.isfinite(x) and x > 0)
    with torch.no_grad():
        h = net.atom_states(
            torch.from_numpy(atoms), torch.from_numpy(edges), torch.from_numpy(bonds)
        )
        ctx = torch.from_numpy(
            context(t.depth, np.full(k, sign > 0), np.full(k, x), frag[0].sum(1) / n)
        )
        args = [
            net,
            h[None],
            torch.ones(1, n),
            torch.from_numpy(adj.astype(np.float32))[None],
            torch.from_numpy(frag),
            ctx[None],
            torch.full((1, k), float(np.log(x)) if known else 0.0),
            torch.full((1, k), known),
        ]
        adduct_model = hasattr(net, "carrier")
        p_keep = np.zeros(k)
        if adduct_model:
            code = ADDUCT_CODE.get(adduct, -1)
            parts = [ctx, adduct_onehot(torch.full((k,), code))]
            if getattr(net, "instruments", False):  # unknown family -> "other"
                ic = INST_CODE.get(instrument, INST_CODE["other"])
                parts.append(torch.nn.functional.one_hot(torch.full((k,), ic), N_INST).float())
            args[5] = torch.cat(parts, 1)[None]
            ls, cl, car = readout_adduct_dense(*args, afeat=torch.from_numpy(atoms)[None])
            p_keep = torch.sigmoid(car[0]).numpy()
        elif getattr(net, "comb_v2", False):  # v6: plain curve, comb v2 (+ instrument)
            if getattr(net, "instruments", False):
                ic = INST_CODE.get(instrument, INST_CODE["other"])
                oh = torch.nn.functional.one_hot(torch.full((k,), ic), N_INST).float()
                args[5] = torch.cat([ctx, oh], 1)[None]
            ls, cl = readout_comb_v2_dense(*args, afeat=torch.from_numpy(atoms)[None])
        else:
            ls, cl = readout_curve_comb_dense(*args)
        logits = torch.cat([ls[0], net.other.reshape(1)])
        share = torch.softmax(logits, 0)[:-1].numpy()
        comb = torch.softmax(cl[0], -1).numpy()
    if COMB_PRIOR is not None:
        comb = np.tile(np.asarray(COMB_PRIOR, float), (len(comb), 1))
    carriers = CARRIERS.get(adduct, (sign * M_PROTON,)) if adduct_model else (sign * M_PROTON,)
    split = [1 - p_keep, p_keep] if len(carriers) == 2 else [np.ones(k)]
    dm = np.array([0.0, D13C, 2 * D13C])
    out_mz, out_wt, prov = [], [], []
    for ci, (c, part) in enumerate(zip(carriers, split, strict=True)):
        mz = t.mass[:, None, None] + c + KS[None, :, None] * M_H + dm[None, None, :]
        wt = (share * part)[:, None, None] * comb[:, :, None] * t.env[:, None, :]
        keep = wt > 0
        out_mz.append(mz[keep])
        out_wt.append(wt[keep])
        if provenance:  # per ion: fragment row (in t.keep order), H shift, 13C count, carrier
            j, ks, iso = np.nonzero(keep)
            prov.append(np.stack([j, KS[ks], iso, np.full(len(j), ci)], 1))
    if provenance:
        return (
            np.concatenate(out_mz),
            np.concatenate(out_wt),
            np.concatenate(prov),
            [CARRIER_NAMES.get(round(c, 3), f"{c:+.3f}") for c in carriers],
        )
    return np.concatenate(out_mz), np.concatenate(out_wt)


class LearnedPhysicsScorer:
    """``score(smiles, spectra)`` like casmi.physics.PhysicsScorer, so it drops into the
    learned ranker's physics rescore (casmi.candidates.learned.physics_rescore): the mean over
    the high-resolution spectra of the log-likelihood of the observed intensity shares under
    the candidate's synthetic spectrum (the curve gate's ``curve_ll``). Fragment tables come
    from the bond-weight physics (same enumeration as in training); NaN for candidates that
    cannot be fragmented or have more than ``max_heavy`` heavy atoms (the gate's limit)."""

    def __init__(
        self,
        model: str,
        barriers: str,
        bond_table: str = "",
        variants: str = "",
        max_heavy: int = 60,
        cache_size: int = 256,
        adduct_model: str = "",
    ):
        from casmi.models.fragapp import load_curve_net
        from casmi.physics import PhysicsScorer

        self.sc = PhysicsScorer(barriers, bond_table, variants=variants, cache_size=cache_size)
        self.net = load_curve_net(model)
        self.max_heavy = max_heavy
        # carrier-head models (fragcurvecomb_adduct*) need each spectrum's adduct: the ranker sets
        # self.adducts (query spectrum order) before scoring; other models ignore it
        self.wants_adducts = hasattr(self.net, "carrier")
        self.adducts: list[str] | None = None
        # hybrid (28 Nov, gate_hybrid_w256_v4): an adduct-aware net only for the spectra whose
        # adduct can stay on the fragment (Na+ / K+ / Cl-), the plain net for all others; curve
        # gate within-formula MRR np 0.554 -> 0.570, nplib 0.675 -> 0.699 vs the plain net alone
        self.adduct_net = load_curve_net(adduct_model) if adduct_model else None
        if self.adduct_net is not None:
            assert hasattr(self.adduct_net, "carrier"), "adduct_model needs a carrier head"
            self.wants_adducts = True

    def score(self, smiles: str, spectra, depth: int | None = None) -> float:
        from rdkit import Chem

        from casmi.bondtable import energy_per_dof
        from casmi.io import low_precision
        from casmi.similarity import aligned, log_likelihood

        self.last_each = np.full(len(spectra), np.nan)
        m = Chem.MolFromSmiles(smiles)
        if m is None or m.GetNumAtoms() > self.max_heavy:
            return np.nan
        t = self.sc.table(smiles, depth)
        if t is None:
            return np.nan
        out = []
        each = np.full(len(spectra), np.nan)  # per-spectrum scores (per-molecule combiner study)
        for j, (mz, it, prec, sign, ce) in enumerate(spectra):
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz) or low_precision(mz):  # the gate scores high-resolution spectra only
                continue
            ad = self.adducts[j] if self.wants_adducts and self.adducts else None
            net = self.net
            if self.adduct_net is not None:
                net = self.adduct_net if ad in ION_KEEPING_ADDUCTS else self.net
                ad = ad if net is self.adduct_net or hasattr(net, "carrier") else None
            z, v = curve_spectrum(
                net, smiles, t, sign, prec, energy_per_dof(ce, prec, t.n_all), adduct=ad
            )
            ob, pr = aligned(mz, it, z, v, prec)
            out.append(log_likelihood(ob, pr))
            each[j] = out[-1]
        self.last_each = each
        return float(np.nanmean(out)) if np.isfinite(out).any() else np.nan
