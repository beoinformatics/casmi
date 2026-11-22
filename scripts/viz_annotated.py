"""Annotated Learned Physics spectra (user, 2026-11-22): for a few queries where Learned Physics
ranks the true structure first, one query spectrum against the true structure's synthetic
spectrum, with the strongest predicted peaks numbered and a table per peak: m/z, observed vs
predicted intensity, the fragment (formula, highlighted in the structure), its H shift, isotope
and ion carrier.

  python scripts/viz_annotated.py --curve artifacts/models/fragcurvecomb_w256/ep9.pt \
      --gate build/gate_w256_ep9.parquet --out build/viz/learned_physics_annotated.html
"""

from __future__ import annotations

import argparse
import html
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Draw import rdMolDraw2D

sys.path.insert(0, str(Path(__file__).parent))
import viz_physics_failures as vpf  # noqa: E402

from casmi.bondtable import energy_per_dof  # noqa: E402
from casmi.chem import adduct_from_mass  # noqa: E402
from casmi.io import low_precision  # noqa: E402
from casmi.learned_physics import curve_spectrum  # noqa: E402
from casmi.models.fragapp import load_curve_net  # noqa: E402
from casmi.physics import DA, LOW, PPM, PhysicsScorer  # noqa: E402

SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
CSS_EXTRA = """
table.ann { border-collapse:collapse; width:100%; font-size:12px; margin-top:8px; }
table.ann th, table.ann td { text-align:left; padding:4px 6px; border-bottom:1px solid var(--grid);
  vertical-align:middle; }
table.ann th { color:var(--text-secondary); font-weight:600; }
table.ann td.num { font-variant-numeric:tabular-nums; }
.frag svg { width:150px; height:100px; }
.frag { color:var(--text-primary); }
.miss { color:var(--text-muted); }
svg.plot text.lab { fill:var(--text-primary); font-size:11px; font-weight:600; }
"""


def hl_svg(smiles: str, atoms) -> str:
    """The molecule with the fragment's atoms (and bonds among them) highlighted."""
    m = Chem.MolFromSmiles(smiles)
    atoms = [int(a) for a in atoms]
    aset = set(atoms)
    bonds = [
        b.GetIdx()
        for b in m.GetBonds()
        if b.GetBeginAtomIdx() in aset and b.GetEndAtomIdx() in aset
    ]
    d = rdMolDraw2D.MolDraw2DSVG(150, 100)
    o = d.drawOptions()
    o.clearBackground = False
    # one label colour for every element (the page's text colour, set below) and a translucent
    # highlight: an OH or NH2 reads the same inside and outside the fragment (user, 2026-11-22:
    # red / dark-blue element labels and white-on-blue labels mixed were irritating)
    o.useBWAtomPalette()
    # broad bands along the fragment's bonds, larger discs: a thin translucent outline was
    # nearly invisible in dark mode and made different fragments look alike (user, 2026-11-22)
    o.highlightBondWidthMultiplier = 14
    o.highlightRadius = 0.45
    col = (0.23, 0.53, 0.9, 0.55)
    d.DrawMolecule(
        m,
        highlightAtoms=atoms,
        highlightBonds=bonds,
        highlightAtomColors={a: col for a in atoms},
        highlightBondColors={b: col for b in bonds},
    )
    d.FinishDrawing()
    s = d.GetDrawingText()
    s = s[s.find("<svg") :].replace("#000000", "currentColor")
    return grey_outside(s, aset, set(bonds))


def grey_outside(svg: str, atoms: set, bonds: set) -> str:
    """Bonds and atom labels outside the fragment in the page's muted grey (user, 2026-11-22):
    RDKit tags each drawn bond 'bond-<i> atom-<a> atom-<b>' and each label 'atom-<i>'."""
    import re

    def fix(m):
        tag = m.group(0)
        c = re.search(r"class='([^']*)'", tag)
        if not c or "currentColor" not in tag:
            return tag
        cls = c.group(1).split()
        if cls[0].startswith("bond-"):
            outside = int(cls[0][5:]) not in bonds
        elif cls[0].startswith("atom-") and len(cls) == 1:
            outside = int(cls[0][5:]) not in atoms
        else:
            return tag
        return tag.replace("currentColor", "var(--text-muted)") if outside else tag

    return re.sub(r"<(path|text|ellipse)[^>]*>", fix, svg)


def ion_formula(mol, atoms, k: int, carrier: str, sign: float, iso: int) -> str:
    """Ion formula: the neutral piece (its atoms with their own H) + k H + the carrier."""
    cnt: dict[str, int] = {}
    for i in atoms:
        a = mol.GetAtomWithIdx(int(i))
        cnt[a.GetSymbol()] = cnt.get(a.GetSymbol(), 0) + 1
        cnt["H"] = cnt.get("H", 0) + a.GetTotalNumHs()
    cnt["H"] = cnt.get("H", 0) + k
    el = carrier[1:]
    if carrier.startswith("+"):
        cnt[el] = cnt.get(el, 0) + 1
    else:  # -H: the deprotonated ion
        cnt["H"] = cnt.get("H", 0) - 1
    order = ["C", "H"] + sorted(e for e in cnt if e not in ("C", "H"))
    f = "".join(f"{e}{cnt[e] if cnt[e] > 1 else ''}" for e in order if cnt.get(e, 0) > 0)
    iso_txt = f" (¹³C×{iso})" if iso else ""
    return f"[{f.translate(SUB)}]{'+' if sign > 0 else '−'}{iso_txt}"


def shift_txt(k: int) -> str:
    return "no H shift" if k == 0 else f"{k:+d} H"


def annotated_mirror(mz, it, smz, swt, prec, labels, top_label) -> str:
    """vpf.mirror_svg plus numbers above the labelled predicted peaks."""
    svg = vpf.mirror_svg(mz, it, smz, swt, prec, "truth", top_label, "true structure")
    x0, x1 = LOW, max(prec, LOW + 10)
    sx = lambda v: vpf.PAD_L + (v - x0) / (x1 - x0) * (vpf.W - vpf.PAD_L - 6)  # noqa: E731
    mid = vpf.PAD_T + (vpf.H - vpf.PAD_T - vpf.PAD_B) / 2
    half = (vpf.H - vpf.PAD_T - vpf.PAD_B) / 2 - 2
    top = max(swt) if len(swt) else 1.0
    txt = []
    for num, m_, w_ in labels:
        y = mid + np.sqrt(w_ / top) * half + 11
        txt.append(
            f'<text class="lab" x="{sx(m_):.1f}" y="{min(y, vpf.H - 2):.1f}" '
            f'text-anchor="middle">{num}</text>'
        )
    return svg.replace("</svg>", "".join(txt) + "</svg>")


def observed_at(mz, it, m_):
    tol = max(m_ * PPM * 1e-6, DA)
    hit = np.abs(mz - m_) <= tol
    return float(it[hit].max()) if hit.any() else 0.0


def case_html(net, sc, qid, spectra, cl, truth_ik, n_cand, insts, top_n) -> str | None:
    smi = dict(cl)[truth_ik]
    mol = Chem.MolFromSmiles(smi)
    t = sc.table(smi)
    if t is None:
        return None
    neutral = Descriptors.ExactMolWt(mol)
    cand = [
        (i, sp)
        for i, sp in enumerate(spectra)
        if len(sp[0]) and not low_precision(sp[0]) and np.isfinite(sp[4]) and sp[4] > 0
    ] or [(i, sp) for i, sp in enumerate(spectra) if len(sp[0]) and not low_precision(sp[0])]
    if not cand:
        return None
    si, (mz, it, prec, sign, ce) = max(cand, key=lambda c: len(c[1][0]))
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    add = adduct_from_mass(prec, neutral) or "adduct ?"
    inst = insts[si] if insts else None
    z, w, prov, cnames = curve_spectrum(
        net, smi, t, sign, prec, energy_per_dof(ce, prec, t.n_all), add, inst, provenance=True
    )
    keep = (z >= LOW) & (z < prec - 0.5)
    z, w, prov = z[keep], w[keep], prov[keep]
    b = np.round(z, 2)
    u, inv = np.unique(b, return_inverse=True)
    tot = np.bincount(inv, weights=w)
    # one slot per fragment (user, 2026-11-22): each bin belongs to its strongest contributor;
    # per fragment (its whole comb, isotopes and carriers) only its most prominent bin is shown
    best_ion = np.full(len(u), -1)
    for i in np.argsort(w):  # ascending: the strongest ion of each bin is written last
        best_ion[inv[i]] = i

    # one comb = one heavy-atom composition: pieces with the same heavy atoms (other atom sets,
    # other cuts, other own H counts) put their H-shift combs on the same masses: one slot
    def heavy(j):
        el = sorted(mol.GetAtomWithIdx(int(i)).GetSymbol() for i in t.fr.atoms[t.keep[j]])
        return tuple(el)

    piece = [heavy(j) for j in range(len(t.keep))]
    frag_of_bin = prov[best_ion, 0]
    best_bin: dict = {}
    for bi in np.argsort(-tot):
        best_bin.setdefault(piece[int(frag_of_bin[bi])], int(bi))
    order = sorted(best_bin.values(), key=lambda bi: -tot[bi])[:top_n]
    obs_max = it.max() if len(it) else 1.0
    rows, labels = [], []
    for num, bi in enumerate(order, 1):
        sel = np.flatnonzero(inv == bi)
        best = sel[np.argmax(w[sel])]
        j, k, iso, ci = (int(v) for v in prov[best])
        atoms = t.fr.atoms[t.keep[j]]
        share_best = w[best] / tot[bi]
        n_contrib = len({tuple(prov[s][:2]) for s in sel})
        obs = observed_at(mz, it, u[bi]) / obs_max
        labels.append((num, u[bi], tot[bi]))
        rows.append(
            f'<tr><td class="num">{num}</td><td class="num">{u[bi]:.2f}</td>'
            f'<td class="num{"" if obs else " miss"}">{obs:.2f}'
            + ("" if obs else " (none)")
            + f'</td><td class="num">{tot[bi] / tot.sum():.3f}</td>'
            f"<td>{ion_formula(mol, atoms, k, cnames[ci], sign, iso)}<br>"
            f'<span class="miss">{shift_txt(k)}, carrier {cnames[ci]} · '
            f"{share_best:.0%} of this peak"
            + (f", {n_contrib} contributors" if n_contrib > 1 else "")
            + f'</span></td><td class="frag">{hl_svg(smi, atoms)}</td></tr>'
        )
    q_e = vpf.e_txt(ce)
    plot = annotated_mirror(mz, it, z, w, prec, labels, f"measured: query spectrum ({add}, {q_e})")
    return (
        f'<div class="case"><b>Query {html.escape(qid)}</b> · true structure ranked 1st of '
        f"{n_cand} by Learned Physics · spectrum shown: {html.escape(add)}, {q_e}"
        f"{', ' + html.escape(inst) if inst else ''}, precursor {prec:.4f}, {len(mz)} peaks"
        f'<div class="row"><div class="mol">{vpf.mol_svg(smi)}</div><div class="meta">'
        f"{html.escape(smi)}</div></div>{plot}"
        '<table class="ann"><tr><th>#</th><th>m/z</th><th>observed (√, rel. to base)</th>'
        "<th>predicted share</th><th>ion: fragment + H shift + carrier</th>"
        "<th>fragment in the structure</th></tr>" + "".join(rows) + "</table></div>"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", required=True)
    ap.add_argument("--gate", required=True, help="curve-gate parquet of the same model")
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--instruments", default="artifacts/cmp/count_query_instruments.pkl")
    ap.add_argument("--scores", default="artifacts/cmp/count_var.parquet")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--n", type=int, default=3, help="cases per split")
    ap.add_argument("--top", type=int, default=8, help="annotated peaks per case")
    ap.add_argument("--min-cand", type=int, default=8)
    ap.add_argument("--max-heavy", type=int, default=35)
    ap.add_argument("--qids", default="")
    ap.add_argument("--out", default="build/viz/learned_physics_annotated.html")
    a = ap.parse_args()
    sc = PhysicsScorer(
        f"{a.phys}/bond_barriers",
        bond_table=f"{a.phys}/bond_table_x.parquet",
        variants=f"{a.phys}/variants.json",
    )
    net = load_curve_net(a.curve)
    Q = pickle.load(open(a.queries, "rb"))
    INST = pickle.load(open(a.instruments, "rb")) if Path(a.instruments).exists() else {}
    w = pd.read_parquet(a.scores, columns=["qid", "split", "ik14", "is_answer"])
    g = pd.read_parquet(a.gate).merge(w, on=["qid", "ik14"])
    g = g[~g.skipped.astype(bool)]
    body = []
    want = [q for q in a.qids.split(",") if q]
    for split in ("np_holdout", "nplib_holdout"):
        body.append(f"<h2>{split}</h2>")
        n = 0
        for qid, x in g[g.split == split].groupby("qid", sort=True):
            if want and qid not in want:
                continue
            s = x.curve_ll.to_numpy(float)
            tr = x[x.is_answer]
            if tr.empty or not np.isfinite(s).any():
                continue
            if not want and (len(x) < a.min_cand or tr.curve_ll.max() < np.nanmax(s)):
                continue  # only cases ranked first, among enough candidates
            sp, cl = Q[qid]
            m = Chem.MolFromSmiles(dict(cl)[tr.ik14.iloc[0]])
            if m is None or (not want and m.GetNumAtoms() > a.max_heavy):
                continue
            h = case_html(net, sc, qid, sp, cl, tr.ik14.iloc[0], len(x), INST.get(qid), a.top)
            if h:
                body.append(h)
                n += 1
                print(f"  {split} {qid}", flush=True)
            if not want and n >= a.n:
                break
    sub = (
        "For queries where Learned Physics ranks the true structure first: one query spectrum "
        "(up, square-root intensity) against the true structure's synthetic spectrum (down), "
        f"the {a.top} strongest fragments numbered, each at its most prominent predicted peak (one "
        "per heavy-atom composition: its H-shift comb, isotopes and carriers count once; 0.01 Da "
        "bins). Per "
        "peak: the observed "
        "intensity at that m/z (0 = no peak), the predicted share of the synthetic spectrum, the "
        "ion that contributes most (fragment formula + H shift + charge carrier; isotope peaks "
        "marked ¹³C) and the fragment's atoms in the structure. Model: "
        f"{html.escape(Path(a.curve).parent.name)}/{html.escape(Path(a.curve).name)}."
    )
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Annotated spectra</title><style>{vpf.CSS}{CSS_EXTRA}</style></head><body>"
        "<div class='viz-root'><h1>Learned Physics: annotated peaks</h1>"
        f"<p class='sub'>{sub}</p>{''.join(body)}</div></body></html>"
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(page)
    print(f"-> {a.out} ({len(page) // 1024} kB)")


if __name__ == "__main__":
    main()
