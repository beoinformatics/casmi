"""Trace one spectrum through the substructure model (subform_v1) and export every stage.

    python scripts/explain_subform.py --out artifacts/explain

Input is a synthetic caffeine [M+H]+ spectrum (textbook fragment m/z, invented intensities),
not competition data. Writes:
  trace.json   every intermediate tensor, for the dashboard
  trace.xlsx   one sheet per stage (input tokens, layer 0..6 residual stream, attention, heads)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D

from casmi import chem
from casmi.annotate import ELEMENTS
from casmi.candidates.db import CandidateDB
from casmi.candidates.subform_scorer import SubformScorer
from casmi.models import featurize as F
from casmi.models.subform import bit_loglik

CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
# textbook caffeine MS/MS fragments (+ 91.054, which caffeine does not produce; the annotator
# still explains it as C7H7+, a valid sub-formula)
PEAKS = [
    (42.0338, 10),
    (56.0495, 4),
    (69.0447, 5),
    (83.0604, 6),
    (91.0542, 3),
    (110.0713, 18),
    (138.0662, 100),
]
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


def fmt_formula(counts) -> str:
    return "".join(f"{e}{'' if c == 1 else c}" for e, c in zip(ELEMENTS, counts) if c > 0)


def bits_of(smiles: str) -> np.ndarray:
    return F.unpack(F.fingerprint(smiles))


def svg(mol, atoms=(), bonds=(), size=(220, 160)) -> str:
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 1.5
    o.setBackgroundColour((1, 1, 1, 0))
    col = {a: (0.95, 0.55, 0.2, 0.6) for a in atoms}
    bcol = {b: (0.95, 0.55, 0.2, 0.6) for b in bonds}
    rdMolDraw2D.PrepareAndDrawMolecule(
        d,
        mol,
        highlightAtoms=list(atoms),
        highlightBonds=list(bonds),
        highlightAtomColors=col,
        highlightBondColors=bcol,
    )
    d.FinishDrawing()
    s = d.GetDrawingText()
    return s[s.find("<svg") :].replace("#000000", "currentColor").replace("#FFFFFF", "none")


def env_atoms(mol, atom: int, radius: int):
    if radius == 0:
        return {atom}, set()
    bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom)
    atoms = {atom}
    for b in bonds:
        bd = mol.GetBondWithIdx(b)
        atoms |= {bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()}
    return atoms, set(bonds)


@torch.no_grad()
def trace(model, b):
    """Re-run SubformModel.forward step by step, keeping the residual stream and attention."""
    mz, it, ok = b["mz"], b["it"].float(), b["ok"]
    mask = it > 0
    rel = (b["precursor_mz"].unsqueeze(-1) - mz).clamp(min=0)
    from casmi.models.subform import N_ION, _formula_feats

    raw = torch.cat(
        [
            model.fourier(mz),
            model.fourier(rel),
            it.unsqueeze(-1),
            _formula_feats(b["counts"]),
            _formula_feats(b["loss"]),
            ok.float().unsqueeze(-1),
            (b["ppm"].float().clamp(-20, 20) / 10).unsqueeze(-1),
            torch.log1p(b["n_alt"].float()).unsqueeze(-1),
        ],
        dim=-1,
    )
    ion = torch.where(ok, b["ion"].long().clamp(min=0), torch.full_like(b["ion"].long(), N_ION - 1))
    x = model.peak_in(raw) + model.ion(ion)
    ce = b["ce"].float()
    meta = (
        model.adduct(b["adduct"])
        + model.mode(b["mode"])
        + model.instrument(b["instrument"])
        + model.ce(torch.stack([ce.clamp(min=0) / 100.0, (ce >= 0).float()], -1))
        + model.parent(
            torch.cat([_formula_feats(b["parent"]), model.fourier(b["precursor_mz"])], -1)
        )
    )
    h = torch.cat([model.cls.expand(x.shape[0], -1, -1) + meta.unsqueeze(1), x], dim=1)
    pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
    stream, attn = [h[0].clone()], []
    for layer in model.encoder.layers:
        xn = layer.norm1(h)
        a, w = layer.self_attn(
            xn, xn, xn, key_padding_mask=pad, need_weights=True, average_attn_weights=False
        )
        h = h + a
        h = h + layer.linear2(layer.activation(layer.linear1(layer.norm2(h))))
        stream.append(h[0].clone())
        attn.append(w[0].clone())
    hn = model.norm(h)
    mol, frag = model.mol_head(hn[:, 0]), model.frag_head(hn[:, 1:])
    return raw[0], stream, attn, mol[0], frag[0], pad[0]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/models/subform_v1")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--out", default="artifacts/explain")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    sc = SubformScorer(args.model, "cpu")
    model = sc.model
    formula = "C8H10N4O2"
    pmz = chem.ion_mz(chem.formula_mass(formula), "[M+H]+")
    mz = np.array([p for p, _ in PEAKS])
    it = np.array([i for _, i in PEAKS], float)
    it = it / it.max()
    spec = [(mz, it)]
    b = sc._batch(formula, spec, [pmz], ["[M+H]+"], ["positive"], [[30.0]], ["timsTOF"])
    n = int((b["it"][0] > 0).sum())
    raw, stream, attn, mol, frag, pad = trace(model, b)
    ref_mol, _ = model(b)
    assert torch.allclose(ref_mol[0], mol, atol=1e-4), "manual trace != model.forward"
    t = n + 1  # CLS + real peaks

    tokens = [
        {"label": "CLS", "kind": "cls", "formula": formula, "detail": "[M+H]+ · 30 eV · timsTOF"}
    ]
    for i in range(n):
        okk = bool(b["ok"][0, i])
        tokens.append(
            {
                "label": f"{float(b['mz'][0, i]):.4f}",
                "kind": "peak",
                "mz": float(b["mz"][0, i]),
                "intensity": float(b["it"][0, i]),
                "ok": okk,
                "formula": fmt_formula(b["counts"][0, i].tolist()) + "+" if okk else "—",
                "loss": fmt_formula(b["loss"][0, i].tolist()) if okk else "—",
                "ppm": float(b["ppm"][0, i]) if okk else None,
                "n_alt": int(b["n_alt"][0, i]),
            }
        )

    # ---- molecule head: probabilities, caffeine bits, bit -> substructure
    p = torch.sigmoid(mol).numpy()
    caf = Chem.MolFromSmiles(CAFFEINE)
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    GEN.GetFingerprint(caf, additionalOutput=ao)
    info = ao.GetBitInfoMap()
    truth = bits_of(CAFFEINE)
    order = np.argsort(-p)
    top_bits = []
    for k in order[:24]:
        e = {"bit": int(k), "p": float(p[k]), "true": bool(truth[k])}
        if k in info:
            a, r = info[k][0]
            atoms, bonds = env_atoms(caf, a, r)
            e["radius"] = int(r)
            e["svg"] = svg(caf, atoms, bonds, (150, 110))
        top_bits.append(e)
    missed = [{"bit": int(k), "p": float(p[k])} for k in np.flatnonzero(truth) if p[k] < 0.5]

    # ---- candidates in the +-10 ppm window, scored exactly as the pipeline would
    db = CandidateDB(args.db)
    win = db.query(chem.formula_mass(formula), 10).reset_index(drop=True)
    fps = np.stack([F.fingerprint(s) for s in win.smiles])
    ll = sc.score(
        win.formula.values, fps, spec, [pmz], ["[M+H]+"], ["positive"], [[30.0]], ["timsTOF"]
    )
    win["ll"] = ll
    win = win.sort_values("ll", ascending=False, na_position="last").reset_index(drop=True)
    caf_ik = chem.inchikey14(CAFFEINE)
    caf_rank = int(np.flatnonzero(win.ik14.values == caf_ik)[0]) + 1
    cands = []
    for i, r in win.head(12).iterrows():
        m = Chem.MolFromSmiles(r.smiles)
        cands.append(
            {
                "rank": i + 1,
                "ik14": r.ik14,
                "formula": r.formula,
                "ll": float(r.ll),
                "is_truth": r.ik14 == caf_ik,
                "tan": float(
                    (bits_of(r.smiles) * truth).sum()
                    / max(1, ((bits_of(r.smiles) + truth) > 0).sum())
                ),
                "svg": svg(m, size=(170, 125)),
            }
        )
    formula_counts = win.formula.value_counts().to_dict()

    # ---- logit lens: decode the CLS token after every layer with the final head
    iso = win[win.formula == formula].reset_index(drop=True)
    iso_bits = torch.from_numpy(np.stack([bits_of(s) for s in iso.smiles]))
    lens = []
    for li, hstate in enumerate(stream):
        lg = model.mol_head(model.norm(hstate[:1]))  # (1, 2048)
        lli = bit_loglik(lg, iso_bits.unsqueeze(0))[0].numpy()
        rank = int((lli > lli[np.flatnonzero(iso.ik14.values == caf_ik)[0]]).sum()) + 1
        pr = torch.sigmoid(lg[0]).numpy()
        pred = pr > 0.5
        tan = float((pred & (truth > 0)).sum() / max(1, (pred | (truth > 0)).sum()))
        lens.append(
            {"layer": li, "rank": rank, "n_iso": len(iso), "tanimoto": tan, "n_on": int(pred.sum())}
        )

    # ---- fragment head per peak
    fp_ = torch.sigmoid(frag[:n]).numpy()  # (n, 2048)
    frag_summary = [
        {
            "charged_on": int((fp_[i, :1024] > 0.5).sum()),
            "neutral_on": int((fp_[i, 1024:] > 0.5).sum()),
            "charged_mean": float(fp_[i, :1024].mean()),
        }
        for i in range(n)
    ]

    params = {
        name: sum(x.numel() for x in mod.parameters())
        for name, mod in [
            ("peak_in", model.peak_in),
            (
                "embeddings",
                torch.nn.ModuleList(
                    [model.ion, model.adduct, model.mode, model.instrument, model.ce, model.parent]
                ),
            ),
            ("encoder", model.encoder),
            ("mol_head", model.mol_head),
            ("frag_head", model.frag_head),
        ]
    }
    params["total"] = sum(x.numel() for x in model.parameters())

    def r(a, d=3):
        return np.round(np.asarray(a, float), d).tolist()

    data = {
        "precursor_mz": pmz,
        "tokens": tokens,
        "raw_dim": int(raw.shape[-1]),
        "raw": r(raw[:n], 3),
        "stream": [r(s[:t], 3) for s in stream],
        "stream_norm": [r(s[:t].norm(dim=-1), 2) for s in stream],
        "attn": [r(a[:, :t, :t], 3) for a in attn],
        "mol_p": r(p, 3),
        "truth_bits": np.flatnonzero(truth).tolist(),
        "top_bits": top_bits,
        "missed": missed,
        "frag_p": r(fp_, 2),
        "frag_summary": frag_summary,
        "candidates": cands,
        "n_window": len(win),
        "formula_counts": formula_counts,
        "caffeine_rank": caf_rank,
        "lens": lens,
        "params": params,
        "caffeine_svg": svg(caf, size=(240, 170)),
    }
    (out / "trace.json").write_text(json.dumps(data))
    write_xlsx(out / "trace.xlsx", data, win)
    print(
        f"tokens {t}, window {len(win)}, caffeine rank {caf_rank}, lens {[x['rank'] for x in lens]}"
    )


def write_xlsx(path, d, win) -> None:
    import pandas as pd
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.utils import get_column_letter

    labels = [tk["label"] for tk in d["tokens"]]
    sheets = {}
    sheets["README"] = pd.DataFrame(
        {
            "sheet": [
                "tokens",
                "raw_features",
                "layer_0 .. layer_6",
                "attn_L1 .. attn_L6",
                "mol_head",
                "frag_head",
                "candidates",
                "logit_lens",
            ],
            "what it holds": [
                "one row per token: CLS (molecule summary) + one per peak, with its formula annotation",
                "the raw number vector each peak becomes before the model (Fourier m/z features, formula counts, ...)",
                "the residual stream: 384 numbers per token after the embedding (0) and after each layer",
                "attention weights: for each head, row = token that reads, column = token it reads from",
                "2048 molecule-bit probabilities (CLS head) next to caffeine's true bits",
                "per peak, 1024 charged-fragment + 1024 neutral-piece bit probabilities",
                "all candidates within 10 ppm, scored by Bernoulli log-likelihood",
                "the CLS token decoded after every layer: where caffeine ranks among its isomers",
            ],
        }
    )
    sheets["tokens"] = pd.DataFrame(d["tokens"])
    sheets["raw_features"] = pd.DataFrame(d["raw"], index=labels[1:])
    for i, s in enumerate(d["stream"]):
        sheets[f"layer_{i}"] = pd.DataFrame(
            s, index=labels, columns=[f"d{j}" for j in range(len(s[0]))]
        )
    for li, a in enumerate(d["attn"]):
        rows = []
        for h, m in enumerate(a):
            for q, row in enumerate(m):
                rows.append({"head": h, "query": labels[q], **dict(zip(labels, row))})
        sheets[f"attn_L{li + 1}"] = pd.DataFrame(rows)
    truth = set(d["truth_bits"])
    sheets["mol_head"] = pd.DataFrame(
        {
            "bit": range(2048),
            "p": d["mol_p"],
            "caffeine_has_bit": [int(k in truth) for k in range(2048)],
        }
    ).sort_values("p", ascending=False)
    sheets["frag_head"] = pd.DataFrame(
        d["frag_p"],
        index=labels[1:],
        columns=[f"chg{j}" for j in range(1024)] + [f"neu{j}" for j in range(1024)],
    )
    sheets["candidates"] = win[["ik14", "smiles", "formula", "ll", "n_pmid"]]
    sheets["logit_lens"] = pd.DataFrame(d["lens"])
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(
                xw,
                sheet_name=name,
                index=name in ("raw_features", "frag_head") or name.startswith("layer"),
            )
        heat = ColorScaleRule(
            start_type="min",
            start_color="3B6FB6",
            mid_type="num",
            mid_value=0,
            mid_color="FFFFFF",
            end_type="max",
            end_color="C8553D",
        )
        prob = ColorScaleRule(
            start_type="num",
            start_value=0,
            start_color="FFFFFF",
            end_type="num",
            end_value=1,
            end_color="C8553D",
        )
        for name in sheets:
            ws = xw.sheets[name]
            ws.freeze_panes = "B2"
            if name.startswith("layer") or name == "raw_features":
                ws.conditional_formatting.add(
                    f"B2:{get_column_letter(ws.max_column)}{ws.max_row}", heat
                )
            if name.startswith("attn") or name == "frag_head":
                c0 = 3 if name.startswith("attn") else 2
                ws.conditional_formatting.add(
                    f"{get_column_letter(c0)}2:{get_column_letter(ws.max_column)}{ws.max_row}", prob
                )
            if name == "mol_head":
                ws.conditional_formatting.add(f"B2:B{ws.max_row}", prob)


if __name__ == "__main__":
    main()
