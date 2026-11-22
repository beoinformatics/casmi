"""Gallery of physics-score failures: observed spectrum mirrored against the predicted spectrum
of the true structure and of its strongest decoys (user, 2026-11-21: focus on the cases we get
wrong, as in boosting).

Picks within-formula gate queries where the physics cosine (today's scorer) ranks the truth
>= --min-rank, up to --n per split, molecules <= --max-heavy heavy atoms. Writes a self-contained
HTML page (inline SVG, no external resources) to build/viz/ (ignored: competition data stays
local).

  python scripts/viz_physics_failures.py --n 4
"""

from __future__ import annotations

import argparse
import html
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from casmi.bondtable import energy_per_dof
from casmi.io import low_precision, low_signal
from casmi.physics import DA, LOW, PPM, PhysicsScorer, cosine

W, H = 520, 220  # plot size (px)
PAD_L, PAD_B, PAD_T = 40, 22, 10
MIN_STICK = 0.03  # synthetic sticks below this share of the tallest (sqrt scale) are not drawn

CSS = """
.viz-root { color-scheme: light;
  --surface-1:#fcfcfb; --surface-2:#f3f2ef; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --text-muted:#8a8984; --grid:#e3e2de; --truth:#2a78d6; --decoy:#eb6834; --obs:#9b9a95; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root {
  color-scheme: dark; --surface-1:#1a1a19; --surface-2:#242422; --text-primary:#f0efec;
  --text-secondary:#c3c2b7; --text-muted:#8f8e88; --grid:#33332f; --truth:#3987e5;
  --decoy:#d95926; --obs:#6f6e69; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --surface-1:#1a1a19;
  --surface-2:#242422; --text-primary:#f0efec; --text-secondary:#c3c2b7; --text-muted:#8f8e88;
  --grid:#33332f; --truth:#3987e5; --decoy:#d95926; --obs:#6f6e69; }
body { margin:0; background:var(--surface-1); }
.viz-root { background:var(--surface-1); color:var(--text-primary);
  font:14px/1.45 system-ui, -apple-system, Segoe UI, sans-serif; padding:16px; max-width:1180px;
  margin:0 auto; }
h1 { font-size:20px; margin:0 0 4px; } h2 { font-size:16px; margin:28px 0 4px; }
.sub { color:var(--text-secondary); margin:0 0 12px; }
.case { background:var(--surface-2); border-radius:10px; padding:12px 14px; margin:14px 0; }
.grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(540px, 1fr)); gap:12px; }
.panel { background:var(--surface-1); border-radius:8px; padding:8px; }
.panel h3 { font-size:13px; margin:0 0 4px; font-weight:600; }
.panel .meta { color:var(--text-secondary); font-size:12px; }
.mol { color:var(--text-primary); } .mol svg { width:180px; height:120px; }
.row { display:flex; gap:10px; align-items:center; }
svg.plot { width:100%; height:auto; max-width:540px; }
svg.plot .axis { stroke:var(--grid); stroke-width:1; }
svg.plot text { fill:var(--text-muted); font-size:10px; }
svg.plot line.k { stroke-width:2; stroke-linecap:round; }
svg.plot line.obs { stroke:var(--obs); } svg.plot line.truth { stroke:var(--truth); }
svg.plot line.decoy { stroke:var(--decoy); } svg.plot line.faint { stroke-opacity:0.35; }
.legend { display:flex; gap:16px; color:var(--text-secondary); font-size:12px; margin:4px 0 0; }
.sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px;
  vertical-align:-1px; }
@media (max-width:600px) { .grid { grid-template-columns:1fr; } }
.scroll { overflow-x:auto; }
.matrix { display:grid; gap:8px; margin-top:8px; min-width:min-content; }
.mhead, .cell, .rlab { background:var(--surface-1); border-radius:8px; padding:6px 8px; }
.mhead h3 { font-size:13px; margin:2px 0; } .mhead.is-truth { outline:2px solid var(--truth); }
.tag { color:var(--truth); font-weight:700; }
.rlab { color:var(--text-secondary); font-size:12px; }
.meta { color:var(--text-secondary); font-size:12px; }
details { margin-top:10px; } summary { cursor:pointer; color:var(--text-secondary); }
"""


def mol_svg(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    d = rdMolDraw2D.MolDraw2DSVG(180, 120)
    o = d.drawOptions()
    o.clearBackground = False
    d.DrawMolecule(m)
    d.FinishDrawing()
    s = d.GetDrawingText()
    # RDKit draws bonds and carbon labels in #000000: use the page's text colour instead, so the
    # structure reads on the dark theme as well (heteroatom colours are kept)
    return s[s.find("<svg") :].replace("#000000", "currentColor")


def matched(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elements of a with an element of b within tolerance."""
    if not len(b):
        return np.zeros(len(a), bool)
    b = np.sort(b)
    tol = np.maximum(a * PPM * 1e-6, DA)
    return np.searchsorted(b, a - tol) < np.searchsorted(b, a + tol, side="right")


COMB_PRIOR = None  # ablation (curve_gate --comb-prior): this H-shift pattern for every fragment


def curve_spectrum(
    net, smiles: str, t, sign: float, prec: float, x: float, adduct=None, instrument=None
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
    out_mz, out_wt = [], []
    for c, part in zip(carriers, split, strict=True):
        mz = t.mass[:, None, None] + c + KS[None, :, None] * M_H + dm[None, None, :]
        wt = (share * part)[:, None, None] * comb[:, :, None] * t.env[:, None, :]
        keep = wt > 0
        out_mz.append(mz[keep])
        out_wt.append(wt[keep])
    return np.concatenate(out_mz), np.concatenate(out_wt)


def measured_cosine(m1, i1, m2, i2) -> float:
    """Cosine of two measured spectra (library intensities are already square-rooted)."""
    if not len(m1) or not len(m2):
        return float("nan")
    m2s = np.sort(m2)
    i2s = np.asarray(i2, float)[np.argsort(m2)]
    num = 0.0
    for m_, v in zip(m1, i1, strict=True):
        tol = max(m_ * PPM * 1e-6, DA)
        lo, hi = np.searchsorted(m2s, m_ - tol), np.searchsorted(m2s, m_ + tol, side="right")
        if hi > lo:
            num += v * i2s[lo:hi].max()
    return float(num / (np.linalg.norm(i1) * np.linalg.norm(i2) + 1e-12))


def decoy_measured(lib, lib_ce, ik14: str, sign: float, prec: float, ce: float):
    """The decoy's own measured spectrum: same polarity and precursor, high resolution,
    energy closest to ``ce`` (known energies preferred). (mz, it, ce, source) or None."""
    meta = lib.meta
    rows = np.flatnonzero(meta.ik14.to_numpy() == ik14)
    pol = "positive" if sign > 0 else "negative"
    best, key = None, None
    for r in rows:
        if meta.ionization_mode.iat[r] != pol or abs(meta.precursor_mz.iat[r] - prec) > 0.02:
            continue
        m_, i_ = lib.spectrum(int(r))
        if low_precision(m_) or len(m_) < 3 or low_signal(np.asarray(i_, float) ** 2):
            continue
        e = lib_ce[r] if r < len(lib_ce) else -1.0
        k = (0 if e > 0 else 1, abs(e - ce) if (e > 0 and np.isfinite(ce) and ce > 0) else 0)
        if key is None or k < key:
            best, key = (np.asarray(m_, float), np.asarray(i_, float), e, meta.ingest_lib.iat[r]), k
    return best


def mirror_svg(mz, it, smz, swt, prec, role: str, top_label: str = "", bottom_who: str = "") -> str:
    """Observed (up, sqrt intensity) vs predicted (down, sqrt weight, merged to 0.01 Da)."""
    keep = (mz >= LOW) & (mz < prec - 0.5)
    mz, it = mz[keep], it[keep]
    k2 = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[k2], swt[k2]
    if len(smz):  # merge predicted sticks into 0.01 Da bins (all of them are drawn)
        b = np.round(smz, 2)
        u, inv = np.unique(b, return_inverse=True)
        swt = np.bincount(inv, weights=swt)
        smz = u
    io = it / it.max() if len(it) else it
    ps = np.sqrt(swt / swt.max()) if len(swt) else swt
    x0, x1 = LOW, max(prec, LOW + 10)
    sx = lambda v: PAD_L + (v - x0) / (x1 - x0) * (W - PAD_L - 6)  # noqa: E731
    mid = PAD_T + (H - PAD_T - PAD_B) / 2
    half = (H - PAD_T - PAD_B) / 2 - 2
    cls = "truth" if role == "truth" else "decoy"
    parts = [
        f'<svg class="plot" viewBox="0 0 {W} {H}" role="img" aria-label="mirror plot">',
        f'<line class="axis" x1="{PAD_L}" x2="{W - 6}" y1="{mid}" y2="{mid}"/>',
    ]
    for t in np.linspace(x0, x1, 6):
        parts.append(f'<text x="{sx(t):.1f}" y="{H - 6}" text-anchor="middle">{t:.0f}</text>')
    top_label = top_label or "measured: query spectrum (true structure)"
    parts.append(f'<text x="{PAD_L + 4}" y="{PAD_T + 10}">{html.escape(top_label)} ↑</text>')
    who = bottom_who or ("true structure" if role == "truth" else "this decoy")
    parts.append(f'<text x="{PAD_L + 4}" y="{H - PAD_B - 4}">synthetic: {who} ↓</text>')
    for m_, v in zip(mz, io, strict=True):
        c = "obs"
        tip = f"observed m/z {m_:.4f}, intensity {v:.2f}"
        parts.append(
            f'<line x1="{sx(m_):.1f}" x2="{sx(m_):.1f}" y1="{mid:.1f}" y2="{mid - v * half:.1f}" '
            f'class="k {c}"><title>{tip}</title></line>'
        )
    for m_, v in zip(smz, ps, strict=True):
        if v < MIN_STICK:  # under ~3 px: invisible, but it made pages of 100 MB
            continue
        tip = f"<title>synthetic m/z {m_:.2f}, weight {v:.2f}</title>" if v >= 0.1 else ""
        parts.append(
            f'<line x1="{sx(m_):.1f}" x2="{sx(m_):.1f}" y1="{mid:.1f}" y2="{mid + v * half:.1f}" '
            f'class="k {cls}">{tip}</line>'
        )
    parts.append("</svg>")
    return "".join(parts)


def library_spectra(lib, lib_ce, ik14: str, sign: float, prec: float, k: int = 3):
    """Up to ``k`` of the molecule's own library spectra: same polarity and precursor (adduct),
    high resolution, distinct energies first. [(mz, it, ce, source)]."""
    meta = lib.meta
    pol = "positive" if sign > 0 else "negative"
    out, seen = [], set()
    for r in np.flatnonzero(meta.ik14.to_numpy() == ik14):
        if meta.ionization_mode.iat[r] != pol or abs(meta.precursor_mz.iat[r] - prec) > 0.02:
            continue
        m_, i_ = lib.spectrum(int(r))
        if low_precision(m_) or len(m_) < 3 or low_signal(np.asarray(i_, float) ** 2):
            continue
        e = float(lib_ce[r]) if r < len(lib_ce) else -1.0
        key = round(e) if e > 0 else None
        if key in seen:
            continue
        seen.add(key)
        out.append((np.asarray(m_, float), np.asarray(i_, float), e, meta.ingest_lib.iat[r]))
    out.sort(key=lambda r: (r[2] <= 0, r[2]))
    return out[:k]


def adduct_of(prec: float, neutral: float) -> str:
    """The test adduct whose neutral mass matches the precursor (within 0.01 Da), else '?'.
    The query cache keeps only the polarity; all candidates share the truth's formula."""
    from casmi.chem import adduct_from_mass

    return adduct_from_mass(prec, neutral) or "adduct ?"


def e_txt(ce) -> str:
    return f"{ce:.0f} eV" if ce is not None and np.isfinite(ce) and ce > 0 else "unknown CE"


def curve_ranked_case(a, sc, curve_net, qid, spectra, cl, is_answer, lib, lib_ce) -> str | None:
    """One query, ranked by Learned Physics: each candidate gets one synthetic spectrum per query
    spectrum (at that spectrum's energy); score = mean log-likelihood over the query's spectra
    (the gate's best variant). Shown: the top 3 and, when it is not among them, the true
    structure. Grid: one row per query spectrum, one column per shown candidate; below, folded,
    each candidate's own library spectra against its synthetic spectrum at their energies."""
    from rdkit.Chem import Descriptors

    from casmi.similarity import aligned, log_likelihood

    smi = dict(cl)
    neutral = Descriptors.ExactMolWt(Chem.MolFromSmiles(cl[0][1]))  # same formula for all
    spectra = sorted(
        spectra,
        key=lambda sp: (-sp[3], not (np.isfinite(sp[4]) and sp[4] > 0), sp[4]),
    )
    scored = []
    for ik, s_ in cl:
        t = sc.table(s_)
        if t is None:
            continue
        per = []  # per query spectrum: (synthetic mz, weights, log-likelihood, cosine)
        for mz_, it_, prec_, sign_, ce_ in spectra:
            mz_, it_ = np.asarray(mz_, float), np.asarray(it_, float)
            z, v = curve_spectrum(
                curve_net,
                s_,
                t,
                sign_,
                prec_,
                energy_per_dof(ce_, prec_, t.n_all),
                adduct_of(prec_, neutral),
            )
            ob, pr = aligned(mz_, it_, z, v, prec_)
            per.append((z, v, log_likelihood(ob, pr), cosine(mz_, it_, z, v, prec_)))
        ll = float(np.nanmean([p_[2] for p_ in per]))
        scored.append((ik, ll, float(np.nanmean([p_[3] for p_ in per])), t, per))
    if not any(is_answer.get(r[0], False) for r in scored):
        return None  # true structure not scorable: nothing to compare against
    scored.sort(key=lambda r: -r[1])
    n = len(scored)
    rank = {r[0]: i + 1 for i, r in enumerate(scored)}
    t_ik = next(r[0] for r in scored if is_answer.get(r[0], False))
    show = scored[:3]
    if rank[t_ik] > 3:
        show = show + [next(r for r in scored if r[0] == t_ik)]
    cols = len(show)
    style = f'style="grid-template-columns: 150px repeat({cols}, minmax(260px, 1fr))"'
    cells = ['<div class="mhead"></div>']
    for ik, ll, cs, _t, _per in show:
        truth = ik == t_ik
        tag = '<span class="tag">TRUE STRUCTURE ✓</span>' if truth else ""
        cells.append(
            f'<div class="mhead{" is-truth" if truth else ""}"><div class="mol">{mol_svg(smi[ik])}'
            f"</div><h3>Rank {rank[ik]} of {n} {tag}</h3>"
            f'<div class="meta">score {ll:.3f} (mean log-likelihood, higher is better)<br>'
            f"mean cosine {cs:.3f}<br>{html.escape(smi[ik])}</div></div>"
        )
    for si, (mz, it, prec, _sign, ce) in enumerate(spectra):
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        add = adduct_of(prec, neutral)
        cells.append(
            f'<div class="rlab"><b>query spectrum {si + 1}</b><br>adduct {html.escape(add)}<br>'
            f"{e_txt(ce)}<br>precursor {prec:.4f}<br>{len(mz)} peaks</div>"
        )
        for ik, _ll, _cs, _t, per in show:
            z, v, lli, csi = per[si]
            truth = ik == t_ik
            cells.append(
                f'<div class="cell"><div class="meta">log-likelihood {lli:.2f} · cosine {csi:.3f}'
                "</div>"
                + mirror_svg(
                    mz,
                    it,
                    z,
                    v,
                    prec,
                    "truth" if truth else "decoy",
                    f"measured: query spectrum {si + 1} ({add}, {e_txt(ce)})",
                    "true structure" if truth else f"candidate ranked {rank[ik]}",
                )
                + "</div>"
            )
    # each candidate's own measured spectra from the reference library, folded
    prec0, sign0 = spectra[0][2], spectra[0][3]
    lib_cells = [
        '<div class="rlab"><b>reference library</b><br>the candidate\'s own spectra '
        "(same adduct), vs its synthetic spectrum at that energy</div>"
    ]
    any_lib = False
    for ik, _ll, _cs, t, _per in show:
        parts = []
        for m_, i_, e_, src in library_spectra(lib, lib_ce, ik, sign0, prec0):
            any_lib = True
            z, v = curve_spectrum(
                curve_net,
                smi[ik],
                t,
                sign0,
                prec0,
                energy_per_dof(e_, prec0, t.n_all),
                adduct_of(prec0, neutral),
            )
            parts.append(
                f'<div class="meta">{html.escape(str(src))}, {e_txt(e_)} · cosine '
                f"{cosine(m_, i_, z, v, prec0):.3f}</div>"
                + mirror_svg(
                    m_,
                    i_,
                    z,
                    v,
                    prec0,
                    "truth" if ik == t_ik else "decoy",
                    f"measured: this candidate, library ({e_txt(e_)})",
                    "this candidate",
                )
            )
        lib_cells.append(
            '<div class="cell">'
            + ("".join(parts) or '<div class="meta">no library spectrum with this adduct</div>')
            + "</div>"
        )
    verdict = (
        "true structure ranked 1st"
        if rank[t_ik] == 1
        else f"true structure ranked {rank[t_ik]} of {n}"
        + ("" if rank[t_ik] <= 3 else " (last column)")
    )
    lib_block = (
        f"<details><summary>Reference-library spectra of these candidates</summary>"
        f'<div class="matrix" {style}>{"".join(lib_cells)}</div></details>'
        if any_lib
        else '<p class="meta">None of these candidates has a library spectrum with this adduct.</p>'
    )
    return (
        f'<div class="case"><b>Query {html.escape(qid)}</b> · {verdict} by Learned Physics · '
        f"{n} candidates with the same formula · {len(spectra)} query spectra (rows). "
        "Each cell: up = that query spectrum, down = the candidate's synthetic spectrum at "
        "that spectrum's energy; the score averages the rows."
        f'<div class="scroll"><div class="matrix" {style}>{"".join(cells)}</div></div>'
        f"{lib_block}</div>"
    )


def curve_ranked_body(a, sc, curve_net, Q, w, lib, lib_ce) -> list[str]:
    """Cases for the Learned Physics page: per split the first --n queries (in a fixed order,
    not chosen by outcome) whose molecules have <= --max-heavy heavy atoms; or --qids."""
    want = [q for q in a.qids.split(",") if q]
    ans = w[w.is_answer]
    body = []
    for split in ("np_holdout", "nplib_holdout"):
        qs = [q for q in want if q in Q] if want else sorted(ans[ans.split == split].qid.unique())
        if want:
            qs = [q for q in qs if (w[w.qid == q].split == split).any()]
        body.append(f"<h2>{html.escape(split)}</h2>")
        picked = 0
        for qid in qs:
            spectra, cl = Q[qid]
            spectra = [sp for sp in spectra if len(sp[0]) and not low_precision(sp[0])]
            if not spectra or len(cl) < 2:  # one candidate: nothing to rank
                continue
            mols = [Chem.MolFromSmiles(s_) for _, s_ in cl]
            if any(m is None or m.GetNumAtoms() > a.max_heavy for m in mols):
                continue
            g = w[w.qid == qid]
            is_answer = dict(zip(g.ik14, g.is_answer, strict=True))
            case = curve_ranked_case(a, sc, curve_net, qid, spectra, cl, is_answer, lib, lib_ce)
            if case is None:
                continue
            body.append(case)
            picked += 1
            print(f"  {split} {qid}", flush=True)
            if not want and picked >= a.n:
                break
    return body


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--scores", default="artifacts/cmp/count_var.parquet")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--n", type=int, default=4, help="cases per split")
    ap.add_argument("--decoys", type=int, default=3)
    ap.add_argument("--min-rank", type=int, default=3)
    ap.add_argument("--max-heavy", type=int, default=40)
    ap.add_argument("--profile", default="", help="comb model for every fragment (PieceGNN)")
    ap.add_argument(
        "--appearance", default="", help="fragment weights from the appearance network (fragapp)"
    )
    ap.add_argument(
        "--curve", default="", help="synthetic spectra from the curve + comb model (fragapp)"
    )
    ap.add_argument(
        "--simple-ranks",
        action="store_true",
        help="with --curve: old layout (cases and ranks from Simple Physics)",
    )
    ap.add_argument("--qids", default="", help="comma-separated queries to show (curve ranking)")
    ap.add_argument("--out", default="build/viz/physics_failures.html")
    a = ap.parse_args()
    sc = PhysicsScorer(
        f"{a.phys}/bond_barriers",
        bond_table=f"{a.phys}/bond_table_x.parquet",
        variants=f"{a.phys}/variants.json",
        profile=a.profile,
        profile_all=bool(a.profile),
    )
    if a.appearance:
        import fragapp_gate as fg
        import torch

        from casmi.models.fragapp import FragAppearance

        fg._NET = FragAppearance()
        fg._NET.load_state_dict(
            torch.load(a.appearance, map_location="cpu", weights_only=False)["state"]
        )
        fg._NET.eval()
    curve_net = None
    if a.curve:
        from casmi.models.fragapp import load_curve_net

        curve_net = load_curve_net(a.curve)
    sc0 = PhysicsScorer(  # today's physics, for the ranks
        f"{a.phys}/bond_barriers",
        bond_table=f"{a.phys}/bond_table_x.parquet",
        variants=f"{a.phys}/variants.json",
    )
    with open(a.queries, "rb") as f:
        Q = pickle.load(f)
    from casmi.candidates.library import SpectralLibrary

    lib = SpectralLibrary("artifacts/library")
    lib_ce = pd.read_parquet("artifacts/ce_inst_cache.parquet", columns=["ce"]).ce.to_numpy()
    w = pd.read_parquet(a.scores, columns=["qid", "split", "ik14", "is_answer", "cos_vAll"])
    w["rank"] = w.groupby("qid").cos_vAll.rank(ascending=False, method="min")
    truth = w[w.is_answer].groupby("qid").first()
    truth["n_cand"] = w.groupby("qid").size()
    body = []
    if curve_net is not None and not a.simple_ranks:
        body = curve_ranked_body(a, sc, curve_net, Q, w, lib, lib_ce)
    for split in ("np_holdout", "nplib_holdout") if not body else ():
        cands = truth[(truth.split == split) & (truth["rank"] >= a.min_rank)].sort_values("rank")
        picked = 0
        body.append(f"<h2>{html.escape(split)}</h2>")
        for qid, tr in cands.iterrows():
            spectra, cl = Q[qid]
            smi = dict(cl)
            mt = Chem.MolFromSmiles(smi[tr.ik14])
            if mt is None or mt.GetNumAtoms() > a.max_heavy:
                continue
            spectra = [sp for sp in spectra if not low_precision(sp[0])]  # high resolution only
            if not spectra:
                continue
            g = w[w.qid == qid].copy()
            g["cos_vAll"] = [sc0.score(smi[ik], spectra) for ik in g.ik14]  # today's physics
            g["rank"] = g.cos_vAll.rank(ascending=False, method="min")
            g = g.sort_values("cos_vAll", ascending=False)
            tr = g[g.is_answer].iloc[0].copy()
            tr["n_cand"] = len(g)
            if tr["rank"] < a.min_rank:
                continue
            dec_all = g[~g.is_answer]

            # the spectrum with the most peaks, known energy preferred
            order = sorted(
                range(len(spectra)),
                key=lambda i: (
                    not low_precision(spectra[i][0]),
                    np.isfinite(spectra[i][4]) and spectra[i][4] > 0,
                    len(spectra[i][0]),
                ),
            )
            mz, it, prec, sign, ce = spectra[order[-1]]
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            measured_dec = {}
            for ik_d in dec_all.ik14:
                fnd = decoy_measured(lib, lib_ce, ik_d, sign, prec, ce)
                if fnd is not None:
                    measured_dec[ik_d] = fnd
                if len(measured_dec) >= a.decoys:
                    break
            if not measured_dec:  # no decoy with its own measured spectrum: not an example
                continue
            dec = dec_all[dec_all.ik14.isin(list(measured_dec))]
            panels = []
            # reference: every fragment of the true structure shows, equal weight, flat H shifts
            tt = sc.table(smi[tr.ik14])
            if tt is not None:
                flat = np.full((len(tt.mass), 7), 1 / 7)
                fz, fw = sc.variants.sticks(tt, sign, np.ones(len(tt.mass)), prec, flat)
                fc = cosine(mz, it, fz, fw, prec)
                panels.append(
                    f'<div class="panel"><div class="row"><div class="mol">{mol_svg(smi[tr.ik14])}'
                    "</div><div><h3>Synthetic spectrum: true structure, all fragments equal "
                    "(no physics)</h3>"
                    f'<div class="meta">cosine this spectrum {fc:.3f} · {len(tt.mass)} fragments, '
                    "each with equal weight<br>reference: the synthetic spectrum if every "
                    f"enumerated fragment showed<br>{html.escape(smi[tr.ik14])}</div></div>"
                    f"</div>{mirror_svg(mz, it, fz, fw, prec, 'truth')}</div>"
                )
            for role, row in [("truth", tr), *[("decoy", r) for _, r in dec.iterrows()]]:
                ik = row.ik14
                t = sc.table(smi[ik])
                if t is None:
                    continue
                # measured spectrum of THIS molecule: the query for the truth, the library for a
                # decoy (never the truth's spectrum under a decoy's name)
                if role == "truth":
                    mz_m, it_m, ce_m, prec_m = mz, it, ce, prec
                    q_e = f"{ce:.0f} eV" if np.isfinite(ce) and ce > 0 else "unknown CE"
                    top = f"measured: query spectrum = true structure ({q_e})"
                    meas_note = ""
                else:
                    mz_m, it_m, ce_m, src = measured_dec[ik]
                    prec_m = prec
                    e_txt = f"{ce_m:.0f} eV" if ce_m > 0 else "unknown CE"
                    top = f"measured: this decoy ({e_txt}, {src})"
                    meas_note = (
                        f"its measured spectrum vs the true structure's: cosine "
                        f"{measured_cosine(mz_m, it_m, mz, it):.2f}"
                    )
                x = energy_per_dof(ce_m, prec_m, t.n_all)
                wt = sc.weights(t, smi[ik], x, sign, ce_m)
                if a.appearance:  # predicted probability that the fragment is seen
                    feats, frac = fg.fragment_features(smi[ik], t)
                    wt = fg.appearance(feats, frac, t.depth, sign > 0, x)
                hp = sc.shift_shares(t, smi[ik], None, sign, prec_m, mz_m, x) if a.profile else None
                smz, swt = sc.variants.sticks(t, sign, wt, prec_m, hp)
                if curve_net is not None:  # the whole synthetic spectrum from the new model
                    smz, swt = curve_spectrum(curve_net, smi[ik], t, sign, prec_m, x)
                c_query = cosine(mz, it, smz, swt, prec)  # synthetic vs the QUERY spectrum
                rk = int(row["rank"])
                n_dec = sum(1 for p_ in panels if "Synthetic spectrum: decoy" in p_)
                label = "True structure" if role == "truth" else f"Decoy {n_dec + 1}"
                kind = "true structure" if role == "truth" else f"decoy {n_dec + 1}"
                panels.append(
                    f'<div class="panel"><div class="row"><div class="mol">{mol_svg(smi[ik])}</div>'
                    f"<div><h3>{label} (Simple Physics rank {rk} of {int(tr.n_cand)})</h3>"
                    f'<div class="meta">up: measured spectrum of this molecule · down: its '
                    f"synthetic spectrum<br>synthetic vs query spectrum: cosine {c_query:.3f}"
                    f"{' · ' + meas_note if meas_note else ''}<br>{html.escape(smi[ik])}</div>"
                    f"</div></div><span hidden>Synthetic spectrum: {kind}</span>"
                    f"{mirror_svg(mz_m, it_m, smz, swt, prec_m, role, top)}</div>"
                )
            ce_txt = f"{ce:.0f} eV" if np.isfinite(ce) and ce > 0 else "unknown CE"
            pol = "positive" if sign > 0 else "negative"
            body.append(
                f'<div class="case"><b>Query {html.escape(qid)}</b> (named after the first '
                "block of the true structure's InChIKey). Each panel: up = that molecule's own "
                "measured spectrum (the query for the true structure; the training library for a "
                "decoy, closest energy), down = its synthetic spectrum. "
                "Truth ranked "
                f"{int(tr['rank'])} "
                f"of {int(tr.n_cand)} by physics · spectrum shown: {pol}, {ce_txt}, precursor "
                f"{prec:.4f}, {len(mz)} peaks"
                f'<div class="grid">{"".join(panels)}</div></div>'
            )
            picked += 1
            if picked >= a.n:
                break
    legend = (
        '<div class="legend"><span><span class="sw" style="background:var(--obs)"></span>'
        'observed spectrum (up)</span><span><span class="sw" style="background:var(--truth)">'
        "</span>synthetic spectrum of the true structure (down)</span><span>"
        '<span class="sw" style="background:var(--decoy)"></span>synthetic spectrum of a decoy '
        "(down)</span></div>"
    )
    curve_mode = curve_net is not None and not a.simple_ranks
    if curve_mode:
        title = "Learned Physics: top candidates per query"
        sub = (
            "High-resolution spectra only. Within-formula gate queries in a fixed order (not "
            f"picked by outcome), molecules with at most {a.max_heavy} heavy atoms. Candidates "
            "(same formula as the true structure) are ranked by Learned Physics (curve + comb "
            f"model, {html.escape(Path(a.curve).name)}): mean log-likelihood of the query's "
            "intensity shares under each candidate's synthetic spectrum, over all of the "
            "query's spectra. Shown: the top 3; when the true structure is not among them, it "
            "follows as a 4th panel with its rank. Up: the query spectrum (square-root "
            "intensity); down: the candidate's synthetic spectrum at the drawn spectrum's "
            "energy. Synthetic sticks shorter than 3 % of the tallest are not drawn. Hover a "
            "stick for values."
        )
        legend = (
            '<div class="legend"><span><span class="sw" style="background:var(--obs)"></span>'
            'query spectrum (up)</span><span><span class="sw" style="background:var(--truth)">'
            "</span>synthetic spectrum of the true structure (down)</span><span>"
            '<span class="sw" style="background:var(--decoy)"></span>synthetic spectrum of '
            "another candidate (down)</span></div>"
        )
    else:
        title = (
            f"Physics score failures{' · Learned Physics (curve + comb model)' if a.curve else ''}"
            f"{' · appearance GNN weights' if a.appearance else ''}"
            f"{' · comb GNN' if a.profile else ''}"
        )
        sub = (
            "High-resolution spectra only. Within-formula gate queries where Simple Physics "
            "(bond-weight physics, submissions 022-024) ranks the true structure 3rd or worse. "
            "Each panel shows one molecule: up its own measured spectrum (square-root intensity; "
            "for the true structure the query spectrum, for a decoy its training-library "
            "spectrum closest in energy), down its synthetic spectrum. Only decoys with a "
            "measured spectrum are shown, cases without any are skipped. Hover a stick for "
            "values."
        )
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{'Learned Physics ranks' if curve_mode else 'Physics failures'}</title>"
        f"<style>{CSS}</style></head><body><div class='viz-root'>"
        f"<h1>{title}</h1><p class='sub'>{sub}</p>"
        f"{legend}{''.join(body)}</div></body></html>"
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(page)
    print(f"-> {a.out} ({len(page) // 1024} kB)")


if __name__ == "__main__":
    main()
