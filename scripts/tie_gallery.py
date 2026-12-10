"""Gallery of tied isomer losses (10 Dec, user request): for each example, the truth's and the
rival's structures (RDKit drawings) and each of the query's spectra as a stick plot, peaks
coloured by which candidate explains them (pieces +- kH, 20 ppm; as frag_indistinguishable.py).
Local file only: the spectra are competition data (CC BY-NC), not for publishing.

    python scripts/tie_gallery.py --out build/tie_gallery.html
"""

from __future__ import annotations

import argparse
import base64
import io
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import AllChem, Draw  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402

sys.path.insert(0, "scripts")
from frag_measurements import match  # noqa: E402

from casmi import chem  # noqa: E402
from casmi.bondtable import BarrierTable  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.sheets import M_H_ATOM, sheet3  # noqa: E402

RDLogger.DisableLog("rdApp.*")
COL = {"both": "#7a7a7a", "truth only": "#1f77b4", "rival only": "#d62728", "neither": "#c9c9c9"}


def png(fig) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def mol_png(m) -> str:
    img = Draw.MolToImage(m, size=(420, 300))
    b = io.BytesIO()
    img.save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


def explained(n, p):
    hit = np.zeros(len(n), bool)
    for k in (0, -1, 1, -2, 2, 3):
        hit |= match(n, p + k * M_H_ATOM)
    return hit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/tie_gallery.html")
    ap.add_argument("--n-np", type=int, default=6)
    ap.add_argument("--n-nplib", type=int, default=4)
    a = ap.parse_args()
    d = pd.read_parquet("build/frag_indistinguishable.parquet")
    ties = d[d.lost & (d.truth_only <= 0.02) & (d.rival_only <= 0.02)]
    ex = pd.concat([ties[ties.split == "np_holdout"].sample(min(a.n_np, (ties.split == "np_holdout").sum()), random_state=1),
                    ties[ties.split == "nplib_holdout"].sample(a.n_nplib, random_state=1)])  # fmt: skip
    smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                             filters=[("ik14", "in", sorted(set(ex.truth) | set(ex.rival)))]).to_pandas().itertuples(index=False))  # fmt: skip
    qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")
    lib = SpectralLibrary("artifacts/library")
    bar = BarrierTable("artifacts/models/physics_v1/bond_barriers")
    fp = lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)  # noqa: E731
    parts = []
    for r in ex.itertuples():
        mt, mr = Chem.MolFromSmiles(smi[r.truth]), Chem.MolFromSmiles(smi[r.rival])
        pt, pr = np.asarray(sheet3(mt, bar).mass, float), np.asarray(sheet3(mr, bar).mass, float)
        tan = DataStructs.TanimotoSimilarity(fp(mt), fp(mr))
        figs = []
        for row, ad in zip(qr.rows[r.qid], qr.adducts[r.qid], strict=True):
            mz, it = lib.spectrum(int(row))
            pmz = float(lib.meta.precursor_mz.iat[int(row)])
            src = str(lib.meta.ingest_lib.iat[int(row)])
            it = it / it.max() * 100
            n = mz - (pmz - chem.neutral_mass(pmz, str(ad)))
            et, er = explained(n, pt), explained(n, pr)
            cls = np.where(et & er, "both", np.where(et, "truth only", np.where(er, "rival only", "neither")))
            fig, ax = plt.subplots(figsize=(10, 3.0))
            for c in ("neither", "both", "truth only", "rival only"):
                s = cls == c
                if s.any():
                    ax.vlines(mz[s], 0, it[s], color=COL[c], lw=1.4, label=f"{c} ({int(s.sum())})")
            ax.axvline(pmz, color="#999", ls=":", lw=1)
            for j in np.argsort(-it)[:8]:
                ax.text(mz[j], it[j] + 2, f"{mz[j]:.4f}", fontsize=7, ha="center", rotation=90, va="bottom")
            ax.set_ylim(0, 135)
            ax.set_xlim(0, pmz * 1.05)
            ax.set_xlabel("m/z")
            ax.set_ylabel("rel. intensity (%)")
            ax.set_title(f"{ad}, precursor m/z {pmz:.4f}, {len(mz)} peaks, source {src}", fontsize=9)
            ax.legend(fontsize=7, loc="upper left", ncol=4, frameon=False)
            figs.append(png(fig))
        parts.append(f"""
<section>
<h2>{r.qid} · {r.split} · {CalcMolFormula(mt)} · Tanimoto {tan:.2f}</h2>
<p>Tally score: truth {r.truth_score:.2f}, rival {r.rival_score:.2f} (rival ranked higher). Intensity explained only by the
truth {r.truth_only * 100:.1f} %, only by the rival {r.rival_only * 100:.1f} %, by both {r.both * 100:.1f} %.</p>
<div class="mols"><figure><img src="data:image/png;base64,{mol_png(mt)}"><figcaption><b>truth</b><br><code>{smi[r.truth]}</code></figcaption></figure>
<figure><img src="data:image/png;base64,{mol_png(mr)}"><figcaption><b>rival</b><br><code>{smi[r.rival]}</code></figcaption></figure></div>
{''.join(f'<img class="spec" src="data:image/png;base64,{f}">' for f in figs)}
</section>""")
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Tied isomer losses</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;background:#fff;color:#222}}
section{{border-top:1px solid #ddd;padding:12px 0 24px}} .mols{{display:flex;gap:24px;flex-wrap:wrap}}
figure{{margin:0;max-width:440px}} figcaption{{font-size:12px;word-break:break-all}} img.spec{{width:100%;margin-top:8px}}
.key span{{display:inline-block;padding:2px 8px;margin-right:8px;color:#fff;border-radius:3px;font-size:12px}}</style></head><body>
<h1>Tied isomer losses (Tally-L4, mass matching ± kH, 20 ppm)</h1>
<p>Queries where Tally ranked a same-formula rival above the truth and neither explains more than 2 % of the intensity
that the other does not. Peak colours: <span class="key"><span style="background:{COL['both']}">both</span><span style="background:{COL['truth only']}">truth only</span><span style="background:{COL['rival only']}">rival only</span><span style="background:{COL['neither']};color:#333">neither</span></span>
Dotted line = precursor. Competition data: local file, do not publish.</p>
{''.join(parts)}</body></html>"""
    with open(a.out, "w") as f:
        f.write(html)
    print(f"wrote {a.out} ({len(ex)} examples)")


if __name__ == "__main__":
    main()
