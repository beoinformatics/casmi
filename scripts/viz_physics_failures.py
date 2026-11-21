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
from casmi.io import low_precision
from casmi.physics import DA, LOW, PPM, PhysicsScorer, cosine

W, H = 520, 220  # plot size (px)
PAD_L, PAD_B, PAD_T = 40, 22, 10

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
.mol svg { width:180px; height:120px; } .row { display:flex; gap:10px; align-items:center; }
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
"""


def mol_svg(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    d = rdMolDraw2D.MolDraw2DSVG(180, 120)
    o = d.drawOptions()
    o.clearBackground = False
    d.DrawMolecule(m)
    d.FinishDrawing()
    s = d.GetDrawingText()
    return s[s.find("<svg") :]


def matched(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elements of a with an element of b within tolerance."""
    if not len(b):
        return np.zeros(len(a), bool)
    b = np.sort(b)
    tol = np.maximum(a * PPM * 1e-6, DA)
    return np.searchsorted(b, a - tol) < np.searchsorted(b, a + tol, side="right")


def mirror_svg(mz, it, smz, swt, prec, role: str) -> str:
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
    parts.append(
        f'<text x="{PAD_L + 4}" y="{PAD_T + 10}">measured: query spectrum (true structure) ↑</text>'
    )
    who = "true structure" if role == "truth" else "this decoy"
    parts.append(f'<text x="{PAD_L + 4}" y="{H - PAD_B - 4}">synthetic: {who} ↓</text>')
    for m_, v in zip(mz, io, strict=True):
        c = "obs"
        tip = f"observed m/z {m_:.4f}, intensity {v:.2f}"
        parts.append(
            f'<line x1="{sx(m_):.1f}" x2="{sx(m_):.1f}" y1="{mid:.1f}" y2="{mid - v * half:.1f}" '
            f'class="k {c}"><title>{tip}</title></line>'
        )
    for m_, v in zip(smz, ps, strict=True):
        faint = ""
        tip = f"synthetic m/z {m_:.2f}, weight {v:.2f}"
        parts.append(
            f'<line x1="{sx(m_):.1f}" x2="{sx(m_):.1f}" y1="{mid:.1f}" y2="{mid + v * half:.1f}" '
            f'class="k {cls}{faint}"><title>{tip}</title></line>'
        )
    parts.append("</svg>")
    return "".join(parts)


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
        fg._NET.load_state_dict(torch.load(a.appearance, weights_only=False)["state"])
        fg._NET.eval()
    sc0 = PhysicsScorer(  # today's physics, for the ranks
        f"{a.phys}/bond_barriers",
        bond_table=f"{a.phys}/bond_table_x.parquet",
        variants=f"{a.phys}/variants.json",
    )
    with open(a.queries, "rb") as f:
        Q = pickle.load(f)
    w = pd.read_parquet(a.scores, columns=["qid", "split", "ik14", "is_answer", "cos_vAll"])
    w["rank"] = w.groupby("qid").cos_vAll.rank(ascending=False, method="min")
    truth = w[w.is_answer].groupby("qid").first()
    truth["n_cand"] = w.groupby("qid").size()
    body = []
    for split in ("np_holdout", "nplib_holdout"):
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
            dec = g[~g.is_answer].head(a.decoys)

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
                x = energy_per_dof(ce, prec, t.n_all)
                wt = sc.weights(t, smi[ik], x, sign, ce)
                if a.appearance:  # predicted probability that the fragment is seen
                    feats, frac = fg.fragment_features(smi[ik], t)
                    wt = fg.appearance(feats, frac, t.depth, sign > 0, x)
                hp = sc.shift_shares(t, smi[ik], None, sign, prec, mz, x) if a.profile else None
                smz, swt = sc.variants.sticks(t, sign, wt, prec, hp)
                c = cosine(mz, it, smz, swt, prec)
                rk = int(row["rank"]) if role == "truth" else int(row["rank"])
                n_dec = sum(1 for p_ in panels if "Synthetic spectrum: decoy" in p_)
                label = (
                    "Synthetic spectrum: true structure"
                    if role == "truth"
                    else f"Synthetic spectrum: decoy {n_dec + 1}"
                )
                panels.append(
                    f'<div class="panel"><div class="row"><div class="mol">{mol_svg(smi[ik])}</div>'
                    f"<div><h3>{label} (physics rank {rk} of {int(tr.n_cand)})</h3>"
                    f'<div class="meta">cosine this spectrum {c:.3f} · query mean '
                    f"{row.cos_vAll:.3f}<br>{html.escape(smi[ik])}</div></div></div>"
                    f"{mirror_svg(mz, it, smz, swt, prec, role)}</div>"
                )
            ce_txt = f"{ce:.0f} eV" if np.isfinite(ce) and ce > 0 else "unknown CE"
            pol = "positive" if sign > 0 else "negative"
            body.append(
                f'<div class="case"><b>Query {html.escape(qid)}</b> (named after the first '
                "block of the true structure's InChIKey). The measured spectrum (upper halves) is "
                "the query's, i.e. the true structure's, and identical in every panel below; "
                "only the synthetic lower halves change. The decoys' own measured spectra are "
                "not shown. "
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
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Physics failures</title><style>{CSS}</style></head><body><div class='viz-root'>"
        f"<h1>Physics score failures{' · appearance GNN weights' if a.appearance else ''}"
        f"{' · comb GNN' if a.profile else ''}</h1>"
        "<p class='sub'>High-resolution spectra only. Within-formula gate queries where today's "
        "physics cosine ranks the true structure 3rd or worse. Each panel: observed spectrum "
        "pointing up (square-root intensity), the physics model's synthetic spectrum for one "
        "candidate pointing down. The observed half is the same in every panel of a case; only "
        "the synthetic half changes. Hover a stick for values.</p>"
        f"{legend}{''.join(body)}</div></body></html>"
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(page)
    print(f"-> {a.out} ({len(page) // 1024} kB)")


if __name__ == "__main__":
    main()
