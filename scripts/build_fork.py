"""Build a private fork of the public 0.514 stack with our Learned Physics as a third scorer.

Source: alexchilton/casmi26-0-514-what-moved-the-board-78-arms (pulled 1 Dec into
data/external/notebooks/..._1201; its code cells are adityaraj0612's exp355 0.514 notebook,
byte-identical). Change (probe 031a): a new cell before the final ICEBERG + GLACIER fusion computes
``_LP_OUT`` = {molecule_id: {smiles: Learned Physics score}} (casmi/fork_overlay.py, inlined),
and the fusion's ``rerank_multi`` gets it as a third score dict at weight ``--lam``.

    python scripts/build_fork.py --out build/kaggle_fork_031a --kernel casmi26-fork514-lp --lam 0.5
    kaggle kernels push -p build/kaggle_fork_031a
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/external/notebooks/alexchilton__casmi26-0-514-what-moved-the-board-78-arms_1201"
FUSION_MARK = "# ===== Forward MS/MS Isomer Fusion: ICEBERG 2.1 + GLACIER"
OLD_CALL = "[_ice_out.get(_mid, {}), _gl_out.get(_mid, {})], [0.5, 0.5]"

LP_CELL = """# ===== casmi (ours): Learned Physics as a third forward-model scorer ({probe}) =====
# Scores every member of a same-formula group in the current top 25 with our hybrid Learned
# Physics; the next cell adds it to z(ICEBERG) + z(GLACIER) at weight {lam}. Fail-safe: any error
# leaves _LP_OUT empty and the fusion runs exactly as the public notebook.
import glob as _glob, os as _os, sys as _sys, time as _time, types as _types
import pandas as _pd
_LP_OUT, _LP_LAM = {{}}, {lam}
_t_lp = _time.time()
try:
    _code = _glob.glob("/kaggle/input/**/casmi_code.json", recursive=True)
    _mods = _glob.glob("/kaggle/input/**/casmi_models.json", recursive=True)
    assert _code and _mods, f"casmi datasets missing (code {{_code}}, models {{_mods}})"
    _sys.path.append(_os.path.join(_os.path.dirname(_code[0]), "code"))
    _fo = _types.ModuleType("casmi_fork_overlay")
    exec({src!r}, _fo.__dict__)
    _scorer = _fo.load_scorer(_os.path.join(_os.path.dirname(_mods[0]), "models"))
    _sub_lp = _pd.read_csv(_os.path.join(ROOT if "ROOT" in globals() else "/kaggle/working",
                                         "submission.csv"), dtype=str, keep_default_na=False)
    _test_lp = _pd.read_parquet(sorted(_glob.glob("/kaggle/input/**/test.parquet", recursive=True),
                                       key=len)[0])
    _el = _time.time() - (NB_T0 if "NB_T0" in globals() else _t_lp)
    # leave room for ICEBERG + GLACIER (2 x 1500 s) and the write-out before the 9 h limit
    _budget = min({budget}, 9 * 3600 - _el - 3000 - 900)
    print(f"LP: elapsed {{_el:.0f}}s, budget {{_budget:.0f}}s, lam {{_LP_LAM}}", flush=True)
    if _budget > 300:
        _LP_OUT = _fo.lp_scores(_sub_lp, _test_lp, _scorer, _budget,
                                log=lambda m: print(m, flush=True))
    if not _LP_OUT:  # fast commit (placeholder lists): prove the scorer runs on a real spectrum
        _g = _test_lp[_test_lp.adduct == "[M+H]+"].head(1)
        _probe = _pd.DataFrame({{"molecule_id": _g.molecule_id.astype(str),
                                "smiles": ["OC(=O)c1ccccc1O;OC(=O)c1ccc(O)cc1"]}})
        print("LP selftest:", _fo.lp_scores(_probe, _g, _scorer, 600,
                                            log=lambda m: print(m, flush=True)), flush=True)
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print(f"LP overlay failed ({{type(_e).__name__}}: {{_e}}); fusion runs without it", flush=True)
    _LP_OUT = {{}} if not isinstance(_LP_OUT, dict) else _LP_OUT
print(f"LP overlay: {{len(_LP_OUT)}} molecules, {{_time.time() - _t_lp:.0f}}s", flush=True)
"""

DCUT_CELL = """# ===== casmi (ours): Dcut ensemble re-ranks each final top 25 ({probe}) =====
# Our 6-model Dcut ensemble (in-house spectrum-structure models, 027e) scores the final top 25;
# each list is re-ordered by 1 / (3 + position) + {lam} / (3 + Dcut rank). Runs after the public
# fusion. Fail-safe: any error leaves submission.csv as the public stack wrote it.
import glob as _glob, os as _os, sys as _sys, time as _time, types as _types
import pandas as _pd
_t_dc = _time.time()
try:
    import torch as _torch
    _code = _glob.glob("/kaggle/input/**/casmi_code.json", recursive=True)
    _mods = _glob.glob("/kaggle/input/**/casmi_models.json", recursive=True)
    assert _code and _mods, f"casmi datasets missing (code {{_code}}, models {{_mods}})"
    _sys.path.append(_os.path.join(_os.path.dirname(_code[0]), "code"))
    _fo = _types.ModuleType("casmi_fork_overlay")
    exec({src!r}, _fo.__dict__)
    _dev = "cuda" if _torch.cuda.is_available() else "cpu"
    _rk = _fo.load_dcut(_os.path.join(_os.path.dirname(_mods[0]), "models"), _dev)
    _sp = _os.path.join(ROOT if "ROOT" in globals() else "/kaggle/working", "submission.csv")
    _sub_dc = _pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _test_dc = _pd.read_parquet(sorted(_glob.glob("/kaggle/input/**/test.parquet", recursive=True),
                                       key=len)[0])
    _el = _time.time() - (NB_T0 if "NB_T0" in globals() else _t_dc)
    _budget = min({budget}, 9 * 3600 - _el - 900)
    print(f"Dcut: elapsed {{_el:.0f}}s, budget {{_budget:.0f}}s, device {{_dev}}", flush=True)
    _dc = _fo.dcut_scores(_sub_dc, _test_dc, _rk, _budget, log=lambda m: print(m, flush=True))
    _c = "smiles" if "smiles" in _sub_dc.columns else "predicted_smiles"
    _new, _nm, _n1 = [], 0, 0
    for _mid, _raw in zip(_sub_dc.molecule_id.astype(str), _sub_dc[_c].astype(str)):
        _l = [x for x in _raw.split(";") if x]
        if _mid in _dc and len(_l) > 1:
            _r = _fo.rrf_order(_l[:25], _dc[_mid], {lam}) + _l[25:]
            _nm += _r != _l
            _n1 += _r[0] != _l[0]
            _l = _r
        _new.append(";".join(_l))
    if _dc:
        _sub_dc[_c] = _new
        _sub_dc.to_csv(_sp, index=False)
    print(f"Dcut rerank: {{len(_dc)}} scored, {{_nm}} reordered, rank 1 changed {{_n1}}",
          flush=True)
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print(f"Dcut overlay failed ({{type(_e).__name__}}: {{_e}}); submission unchanged", flush=True)
print(f"Dcut overlay: {{_time.time() - _t_dc:.0f}}s", flush=True)
"""

DCUT_NOTE = """# casmi (bindewald) private probe {probe}: public 0.514 stack + our Dcut ensemble

Private fork for a leaderboard probe. Base: adityaraj0612/casmi26-exp355-0511-icegl-only (0.514),
via alexchilton/casmi26-0-514-what-moved-the-board-78-arms, code cells unchanged (plus the ICEBERG
wheel fix). One change: a last cell re-ranks each final top 25 by rank fusion of the public order
(weight 1) and our in-house Dcut ensemble (weight {lam}). Not a final candidate until scored.
"""

# The ICEBERG package bundles an RDKit wheel for cp312 only; our account's image runs a newer
# CPython (pip install failed in the 031a commit run, as in 026o). Same fix as
# pipeline._ice_wheels_for_python:
# copy the package with a matching wheel from bindewald/casmi26-icewheels. Applied to every build,
# so the control (--control) is the public stack as it runs on the author's image.
OLD_ICE = "_ice_pkg = str(_ice_hits[0].parent)"
ICE_CELL = """# ===== casmi (ours): ICEBERG RDKit wheel for this interpreter (env fix) =====
import glob as _glob, os as _os, shutil as _shutil, sys as _sys


def _casmi_ice_wheels(pkg):
    tag = f"cp{_sys.version_info.major}{_sys.version_info.minor}"
    own = _glob.glob(_os.path.join(pkg, "wheels", "rdkit-*"))
    if not own or any(f"-{tag}-" in _os.path.basename(w) for w in own):
        return pkg
    alt = [w for w in _glob.glob("/kaggle/input/**/rdkit-2025.*.whl*", recursive=True)
           if f"-{tag}-" in _os.path.basename(w) and "x86_64" in w]
    if not alt:
        print(f"ICEBERG: no RDKit 2025 wheel for {tag} attached; bundled {own}", flush=True)
        return pkg
    dst = "/tmp/ice_pkg"
    if not _os.path.isdir(dst):
        _shutil.copytree(pkg, dst, ignore=_shutil.ignore_patterns("rdkit-*", "__pycache__"))
        name = _os.path.basename(alt[0])
        name = name if name.endswith(".ice") else name + ".ice"
        _shutil.copy(alt[0], _os.path.join(dst, "wheels", name))
    print(f"ICEBERG: package copied to {dst} with {_os.path.basename(alt[0])} for {tag}",
          flush=True)
    return dst
"""

DCH_CELL = """# ===== casmi (ours): Dcut candidate channel before ICEBERG + GLACIER ({probe}) =====
# Stage 1: for the leading formulas of each list, our 6-model Dcut ensemble scores all
# candidate-DB isomers plus the list's own members; isomers in Dcut's top 3 that the list lacks
# are inserted after the group's {insert_at} member (list length unchanged). Stage 2 is the public
# fusion cell below, unchanged: it re-sorts same-formula groups by z(position) + 0.5 z(ICEBERG)
# + 0.5 z(GLACIER). Fail-safe: any error leaves submission.csv as the public stack wrote it.
import glob as _glob, os as _os, sys as _sys, time as _time, types as _types
import pandas as _pd
_t_dch = _time.time()
try:
    import torch as _torch
    _code = _glob.glob("/kaggle/input/**/casmi_code.json", recursive=True)
    _mods = _glob.glob("/kaggle/input/**/casmi_models.json", recursive=True)
    _arts = _glob.glob("/kaggle/input/**/casmi_dataset.json", recursive=True)
    assert _code and _mods and _arts, f"casmi datasets missing ({{_code}}, {{_mods}}, {{_arts}})"
    _sys.path.append(_os.path.join(_os.path.dirname(_code[0]), "code"))
    _fo = _types.ModuleType("casmi_fork_overlay")
    exec({src!r}, _fo.__dict__)
    _dev = "cuda" if _torch.cuda.is_available() else "cpu"
    _rk = _fo.load_dcut(_os.path.join(_os.path.dirname(_mods[0]), "models"), _dev)
    _db, _fp = _fo.load_db(_os.path.dirname(_arts[0]))
    _sp = _os.path.join(ROOT if "ROOT" in globals() else "/kaggle/working", "submission.csv")
    _sub_ch = _pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _test_ch = _pd.read_parquet(sorted(_glob.glob("/kaggle/input/**/test.parquet", recursive=True),
                                       key=len)[0])
    _el = _time.time() - (NB_T0 if "NB_T0" in globals() else _t_dch)
    # leave room for ICEBERG + GLACIER (2 x 1500 s) and the write-out before the 9 h limit
    _budget = min({budget}, 9 * 3600 - _el - 3000 - 900)
    print(f"Dcut channel: elapsed {{_el:.0f}}s, budget {{_budget:.0f}}s, {{_dev}}", flush=True)
    _new_ch, _st_ch = _fo.dcut_channel(_sub_ch, _test_ch, _rk, _db, _fp, _budget,
                                       insert_at="{insert_at}",
                                       log=lambda m: print(m, flush=True))
    if _new_ch:
        _c = "smiles" if "smiles" in _sub_ch.columns else "predicted_smiles"
        _sub_ch[_c] = [";".join(_new_ch[m]) if m in _new_ch else r
                       for m, r in zip(_sub_ch.molecule_id.astype(str), _sub_ch[_c])]
        _sub_ch.to_csv(_sp, index=False)
    print(f"Dcut channel: {{len(_new_ch)}} lists changed", flush=True)
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print(f"Dcut channel failed ({{type(_e).__name__}}: {{_e}}); submission unchanged", flush=True)
print(f"Dcut channel overlay: {{_time.time() - _t_dch:.0f}}s", flush=True)
"""

DCH_NOTE = """# casmi (bindewald) private probe {probe}: public 0.514 stack + Dcut candidate channel

Private fork for a leaderboard probe. Base: adityaraj0612/casmi26-exp355-0511-icegl-only (0.514),
via alexchilton/casmi26-0-514-what-moved-the-board-78-arms, code cells unchanged (plus the ICEBERG
wheel fix). One change: before the public ICEBERG + GLACIER fusion, our in-house Dcut ensemble
adds up to 4 same-formula isomers per list from our candidate DB; the fusion then ranks them.
Not a final candidate until scored.
"""

# Probe 031f: GLACIER also scores [M-H]- spectra, only for molecules without an [M+H]+ / [M+Na]+
# spectrum (stock checkpoint; EXPERIMENTS 2 Dec: [M-H]- MRR 0.58 vs chance 0.29).
OLD_GL = "_gl_out = _gl_fuse.run_gl(_gl_pkg, _items,"
NEW_GL = (
    "_gl_out = _gl_fuse.run_gl(_casmi_gl_neg_pkg(_gl_pkg), "
    "_casmi_gl_neg_items(_items, _test_df, _ice_fuse),"
)
GLNEG_CELL = """# ===== casmi (ours): GLACIER on [M-H]- for negative-only molecules (031f) =====

# The public fusion scores only [M+H]+ / [M+Na]+ spectra; molecules without one get no
# forward-model signal. Here GLACIER (stock checkpoint, which has an [M-H]- adduct slot) also
# scores their [M-H]- spectra. Molecules with a positive spectrum are unchanged. Fail-safe: on
# any error both helpers return their input unchanged.
import os as _os, shutil as _shutil


def _casmi_gl_neg_pkg(pkg):
    try:
        dst = "/tmp/gl_pkg_neg"
        if not _os.path.isdir(dst):
            _shutil.copytree(pkg, dst, ignore=_shutil.ignore_patterns("__pycache__"))
        p = _os.path.join(dst, "gl_runner.py")
        r = open(p).read()
        a, b = "COV = ('[M+H]+', '[M+Na]+')", "return bool(pos and sp.get('adduct') in COV)"
        if r.count(a) == 1 and r.count(b) == 1:
            r = r.replace(a, "COV = ('[M+H]+', '[M+Na]+', '[M-H]-')")
            r = r.replace(b, "return bool(sp.get('adduct') in COV)")
            open(p, "w").write(r)
        elif "'[M-H]-')" not in r:
            print("GL neg: runner changed upstream, using the original", flush=True)
            return pkg
        print("GL neg: runner patched", flush=True)
        return dst
    except Exception as e:
        print(f"GL neg: pkg patch failed ({e}); original runner", flush=True)
        return pkg


def _casmi_gl_neg_items(items, test_df, ice_fuse):
    try:
        out, n = [], 0
        for it in items:
            if it.get("spectra"):
                out.append(it)
                continue
            m = test_df.molecule_id.astype(str) == it["mid"]
            g = test_df[m & (test_df.adduct == "[M-H]-")]
            sp = ice_fuse.build_ice_input(g, {it["mid"]: it["cands"]}, covered_only=False)
            sp = sp[0]["spectra"] if sp else []
            if sp:
                n += 1
            out.append(dict(it, spectra=sp))
        print(f"GL neg: {n} negative-only molecules get [M-H]- spectra", flush=True)
        return out
    except Exception as e:
        print(f"GL neg: items failed ({e}); unchanged", flush=True)
        return items
"""

GLNEG_NOTE = """# casmi (bindewald) private probe {probe}: 0.514 stack + GLACIER on [M-H]- spectra

Private fork for a leaderboard probe. Base: adityaraj0612/casmi26-exp355-0511-icegl-only (0.514),
via alexchilton/casmi26-0-514-what-moved-the-board-78-arms, code cells unchanged (plus the ICEBERG
wheel fix). One change: for molecules without an [M+H]+ / [M+Na]+ spectrum, the stock GLACIER
also scores their [M-H]- spectra in the final same-formula fusion. Not a final candidate until
scored.
"""

NOTE = """# casmi (bindewald) private probe {probe}: public 0.514 stack + our Learned Physics

Private fork for a leaderboard probe. Base: adityaraj0612/casmi26-exp355-0511-icegl-only (0.514),
via alexchilton/casmi26-0-514-what-moved-the-board-78-arms, code cells unchanged. One change: our
Learned Physics (in-house forward model) joins ICEBERG + GLACIER in the final same-formula fusion
at weight {lam}. Not a final candidate until scored.
"""

DCUT_FUSE_NOTE = """# casmi (bindewald) private probe {probe}: 0.514 stack + Dcut in the fusion

Private fork for a leaderboard probe. Base: adityaraj0612/casmi26-exp355-0511-icegl-only (0.514),
via alexchilton's 78-arms copy, code cells unchanged (plus the ICEBERG wheel fix). One change: our
in-house Dcut ensemble (6 spectrum-structure models) joins ICEBERG + GLACIER as a third scorer in
the final same-formula fusion at weight {lam}, on the same [M+H]+ / [M+Na]+ spectra GLACIER uses.
Not a final candidate until scored.
"""

# 031h: turn the LP cell into a Dcut cell (dcut_scores has lp_scores' signature)
DCUT_FUSE_SUBS = [
    ("Learned Physics as a third forward-model scorer", "Dcut ensemble as a third scorer"),
    (
        "in the current top 25 with our hybrid Learned\n# Physics;",
        "in the current top 25 with our Dcut\n"
        "# ensemble (mean z of 6 nets, [M+H]+/[M+Na]+ spectra);",
    ),
    (
        "    _scorer = _fo.load_scorer(_os.path.join(_os.path.dirname(_mods[0]), \"models\"))\n",
        "    import torch as _torch\n"
        "    _scorer = _fo.load_dcut(_os.path.join(_os.path.dirname(_mods[0]), \"models\"),\n"
        "                            \"cuda\" if _torch.cuda.is_available() else \"cpu\")\n",
    ),
    (
        "                                       key=len)[0])\n",
        "                                       key=len)[0])\n"
        "    _test_lp = _test_lp[_test_lp.adduct.isin([\"[M+H]+\", \"[M+Na]+\"])]\n",
    ),
    ("        _LP_OUT = _fo.lp_scores(", "        _LP_OUT = _fo.dcut_scores("),
    (
        "        print(\"LP selftest:\", _fo.lp_scores(",
        "        print(\"LP selftest:\", _fo.dcut_scores(",
    ),
]

# 038a (10 Dec): turn the LP cell into a Tally cell (tally_scores has lp_scores' signature)
TALLY_FUSE_SUBS = [
    ("Learned Physics as a third forward-model scorer", "Tally (in-house SheetNet) as a third scorer"),
    (
        "in the current top 25 with our hybrid Learned\n# Physics;",
        "in the current top 25 with our Tally-L2\n"
        "# (answer sheets + explicit mass matching, all spectra);",
    ),
    (
        "    _scorer = _fo.load_scorer(_os.path.join(_os.path.dirname(_mods[0]), \"models\"))\n",
        "    _tl = _glob.glob(\"/kaggle/input/**/sheetnet_tl2/model.pt\", recursive=True)\n"
        "    assert _tl, \"Tally weights (casmi26-tally sheets/sheetnet_tl2) missing\"\n"
        "    _scorer = _fo.load_tally(_tl[0], _os.path.join(_os.path.dirname(_mods[0]), \"models\",\n"
        "                                                  \"physics_v1\", \"bond_barriers\"))\n",
    ),
    ("        _LP_OUT = _fo.lp_scores(", "        _LP_OUT = _fo.tally_scores("),
    (
        "        print(\"LP selftest:\", _fo.lp_scores(",
        "        print(\"LP selftest:\", _fo.tally_scores(",
    ),
]

TALLY_FUSE_NOTE = """# casmi (bindewald) private probe {probe}: public 0.514 stack + our Tally

Private fork for a leaderboard probe. Base: adityaraj0612/casmi26-exp355-0511-icegl-only (0.514),
via alexchilton/casmi26-0-514-what-moved-the-board-78-arms, code cells unchanged (plus the ICEBERG
wheel fix). One change: our in-house Tally-L2 (SheetNet: molecule-aware answer sheets + explicit
mass matching) joins ICEBERG + GLACIER as a third scorer in the final same-formula fusion at
weight {lam}. Not a final candidate until scored.
"""

ORG_CELL_TAIL = """
# ===== casmi (ours): source-organism prior (COCONUT organisms -> NCBI Taxonomy), 038c =====
_ORG_OUT, _ORG_LAM = {{}}, {lam}
try:
    _of = _glob.glob("/kaggle/input/**/organism_flags.parquet", recursive=True)
    assert _of, "organism_flags.parquet (casmi26-organism) missing"
    _sub_org = _pd.read_csv(_os.path.join(ROOT if "ROOT" in globals() else "/kaggle/working",
                                          "submission.csv"), dtype=str, keep_default_na=False)
    _ORG_OUT = _fo.organism_scores(_sub_org, _of[0], log=lambda m: print(m, flush=True))
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print(f"organism overlay failed ({{type(_e).__name__}}: {{_e}}); fusion runs without it", flush=True)
    _ORG_OUT = {{}}
print(f"organism overlay: {{len(_ORG_OUT)}} molecules, lam {{_ORG_LAM}}", flush=True)
"""

# ---- removal probes R1-R5 (4 Dec): what each part of the 0.514 stack is worth ----------------
# Fork cell indices are those of the pulled notebook (SRC); frozen cell indices those of the pinned
# 0.465 pipeline inside fork cell 9 (FROZEN_B64, executed by runner.py after a SHA-256 check).
FORK_SKIP = {
    "R3": [22, 29],  # P5 tail (generated candidates on ranks 3-25), virtual natural-product tier
    "R5": list(range(13, 30)) + [31],  # every overlay after the neural consensus (cell 12)
}
FROZEN_SUBS = {
    "R1": [  # PubChem channel: never run; PC stays {} ("PUBCHEM CHANNEL FAILED -> base lists only")
        (
            "try:\n    rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py'",
            "try:\n    raise RuntimeError('casmi R1: PubChem channel off')\n"
            "    rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py'",
            34,
        )
    ],
    "R2": [  # Engine 2: runs, but every list is emptied (keys kept for the coverage assert)
        (
            "    ENG = json.load(open('/kaggle/working/eng_lists.json'))\n",
            "    ENG = json.load(open('/kaggle/working/eng_lists.json'))\n"
            "    ENG = {k: {**v, 'smiles': [], 'keys': []} for k, v in ENG.items()}  # casmi R2\n"
            "    print('casmi R2: Engine 2 lists emptied for', len(ENG), 'mols', flush=True)\n",
            32,
        )
    ],
    "R3": [  # Engine 1 without candidate generation
        ("EngineCfg(generate=True)", "EngineCfg(generate=False)", 36),
    ],
    "R4": [  # Engine 1 library without the external reference spectra (train spectra only)
        (
            "_EXTERNAL_REFERENCE_STATE = _build_external_reference_cache("
            "'work', TABLE, _EXTERNAL_REFERENCE_PINS)",
            "_EXTERNAL_REFERENCE_STATE = dict(path=None, added=0, keys=0, base_rows=0, "
            "error='casmi R4: external reference spectra off')",
            36,
        )
    ],
}
# smoke-only acceptance checks that expect every part to produce output (off in the scoring rerun)
SMOKE_ENG_PC = (
    "        assert all(eng[mid]['smiles'] and pc.get(mid, {}).get('pc') for mid in processed)\n",
    "        pass  # casmi removal probe: smoke check of Engine 2 / PubChem output off\n",
    50,
)
SMOKE_N1 = (  # without Engine 2 the frozen ICEBERG/GLACIER stage has no candidates (BASE_ICE False)
    "    print('[N1] FAILED -> H1 behaviour (no N1 GL scores):', repr(e)[:600], flush=True)\n"
    "    if not IS_RERUN:\n        raise\n",
    "    print('[N1] FAILED -> H1 behaviour (no N1 GL scores):', repr(e)[:600], flush=True)\n"
    "    if not IS_RERUN and False:  # casmi R2: smoke re-raise off\n        raise\n",
    41,
)
FROZEN_SUBS["R1"].append(SMOKE_ENG_PC)
FROZEN_SUBS["R2"] += [SMOKE_ENG_PC, SMOKE_N1]

# ---- graft probe G1 (5 Dec): our 029a lists in place of Engine 1's ranked lists -------------------
# Everything else of the 0.514 stack stays: Engine 1 still runs (its lib_max drives the PubChem gate,
# its parents feed the P5 tail), Engine 2, the PubChem channel, promotion, ICEBERG + GLACIER, the
# neural consensus and every overlay. Question: is the fork's assembly or its scorer the lever?
G1_DIR = "/kaggle/working/casmi_g1"
G1_RUNNER = r'''
import glob, os, sys, time, traceback
G1 = sys.argv[1]
open(os.path.join(G1, "STARTED"), "w").write(str(time.time()))
try:
    t0 = time.time()
    def find(pattern):
        hits = sorted(glob.glob(pattern, recursive=True))
        assert hits, f"not found: {pattern}"
        return hits[0]
    root = os.path.dirname(find("/kaggle/input/**/casmi_dataset.json"))
    code_dir = os.path.join(os.path.dirname(find("/kaggle/input/**/casmi_code.json")), "code")
    sys.path.insert(0, code_dir)
    merged = os.path.join(G1, "artifacts")
    os.makedirs(merged, exist_ok=True)
    for name in os.listdir(root):
        if name != "models":
            os.symlink(os.path.join(root, name), os.path.join(merged, name))
    os.symlink(os.path.join(os.path.dirname(find("/kaggle/input/**/casmi_models.json")), "models"),
               os.path.join(merged, "models"))
    x = os.path.dirname(find("/kaggle/input/**/casmi_libext.json"))
    for name in os.listdir(x):
        if name.startswith(("library_ext", "analog")) and not os.path.exists(os.path.join(merged, name)):
            os.symlink(os.path.join(x, name), os.path.join(merged, name))
    t = os.path.dirname(find("/kaggle/input/**/casmi26-db-np/**/casmi_tier.json"))
    os.symlink(os.path.join(t, "db_cur"), os.path.join(merged, "db_cur"))
    import rdkit
    assert rdkit.__version__ == "2026.03.3", rdkit.__version__
    import json
    import casmi
    assert casmi.__file__.startswith(code_dir), f"wrong casmi package: {casmi.__file__}"
    from casmi import pipeline
    CFG = json.loads(sys.argv[3])
    print("casmi G1 runner: code", code_dir, "| cfg", CFG, flush=True)
    pipeline.run(sys.argv[2], merged, os.path.join(G1, "submission.csv"), cfg=CFG)
    open(os.path.join(G1, "DONE"), "w").write(f"{time.time() - t0:.0f}")
    print(f"casmi G1 runner: done in {time.time() - t0:.0f}s", flush=True)
except BaseException:
    open(os.path.join(G1, "FAILED"), "w").write(traceback.format_exc())
    raise
'''
G1_CELL = """# ===== casmi (ours, probe {probe}): launch our own pipeline (029a) in the background =====
# Writes {g1}/submission.csv; frozen cell 39 (Engine 1 base lists) waits for it and puts our lists
# in place of Engine 1's. Commit run: the same 12 smoke molecules as the frozen pipeline.
import json as _json, os as _os, subprocess as _sp, sys as _sys
import pandas as _pd
_G1 = {g1!r}
_os.makedirs(_G1, exist_ok=True)
for _f in ("STARTED", "DONE", "FAILED"):
    assert not _os.path.exists(_os.path.join(_G1, _f)), "start from a fresh session"
_test = str(COMP / "test.parquet")
if not IS_RERUN:  # commit: the frozen smoke subset (sorted molecule ids, first 12)
    _full = _pd.read_parquet(_test)
    _keep = sorted(_full.molecule_id.unique())[:12]
    _test = _os.path.join(_G1, "test_smoke.parquet")
    _full[_full.molecule_id.isin(_keep)].to_parquet(_test)
    del _full
open(_os.path.join(_G1, "runner.py"), "w").write({runner!r})
_G1_PROC = _sp.Popen([_sys.executable, _os.path.join(_G1, "runner.py"), _G1, _test, {cfg!r}],
                     cwd=_G1, stdout=open(_os.path.join(_G1, "run.log"), "w"), stderr=_sp.STDOUT)
print("casmi G1: own pipeline launched, pid", _G1_PROC.pid, "| test", _test, flush=True)
"""
G1_OVERRIDE = """'''casmi G1: our own pipeline's (029a) lists replace Engine 1's ranked lists; lib_max stays.'''
_G1 = {g1!r}
_t_g1 = time.time()
for _i in range(40):
    if os.path.exists(_G1 + '/STARTED'):
        break
    time.sleep(15)
assert os.path.exists(_G1 + '/STARTED'), 'casmi G1: own pipeline was not launched'
while not (os.path.exists(_G1 + '/DONE') or os.path.exists(_G1 + '/FAILED')):
    time.sleep(15)
print(f'casmi G1: waited {{time.time() - _t_g1:.0f}}s for the own pipeline', flush=True)
if os.path.exists(_G1 + '/FAILED'):
    raise RuntimeError('casmi G1: own pipeline failed: ' + open(_G1 + '/FAILED').read()[-3000:])
from rdkit import Chem as _GC
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _GF
_own = pd.read_csv(_G1 + '/submission.csv', dtype=str, keep_default_na=False)
_own = dict(zip(_own.molecule_id.astype(str), _own.smiles.astype(str)))
_n_g1 = 0
for _mid in list(BASE):
    _l = [s for s in _own.get(str(_mid), '').split(';') if s]
    if not _l:
        continue
    _lm = BASE[_mid][2]
    _s2, _k2 = [], []
    for _s in _l:
        _k = chem.score_key(_s) or _s
        if _k not in _k2:
            _s2.append(_s); _k2.append(_k)
    _f2 = []
    for _s in _s2:
        _m = _GC.MolFromSmiles(_s)
        _f2.append(_GF(_m) if _m is not None else '')
    BASE[_mid] = (_s2, _k2, _lm, [float(len(_s2) - i) for i in range(len(_s2))], _f2)
    _n_g1 += 1
print(f'casmi G1: {{_n_g1}} of {{len(BASE)}} Engine 1 lists replaced by the own pipeline', flush=True)
assert _n_g1 >= 0.95 * len(BASE), f'casmi G1: only {{_n_g1}} of {{len(BASE)}} lists replaced'
'''Keep ranked overflow for append-only final coverage.'''
"""
FROZEN_SUBS["G1"] = [
    (
        "'''Keep ranked overflow for append-only final coverage.'''\n",
        G1_OVERRIDE.format(g1=G1_DIR),
        39,
    )
]
# combined probes (5 Dec): G1 minus one part, to split G1's +0.063 assembly gain on our lists
FROZEN_SUBS["G1R1"] = FROZEN_SUBS["G1"] + FROZEN_SUBS["R1"]
FROZEN_SUBS["G1R2"] = FROZEN_SUBS["G1"] + FROZEN_SUBS["R2"]

FORK_SUBS = {
    "R4": [  # external-library rank-1 overlay: keeps writing its pre-file (read by cells 24, 29)
        (
            "    # Locate test.parquet\n",
            "    print('[apex-extlib] casmi R4: overlay off', flush=True)\n"
            "    return\n    # Locate test.parquet\n",
            20,
        )
    ],
}
ABLATIONS = {
    "R1": "the PubChem channel (105M-structure PubChem tier search + its promotion gate)",
    "R2": "Engine 2 (second ranker over COCONUT / ChEBI / LIPID MAPS / PubChemLite candidates)",
    "R3": "candidate generation (Engine 1 analogues, the P5 tail and the virtual NP tier)",
    "R4": "the external reference spectra (Engine 1 library + the extlib rank-1 overlay)",
    "R5": "every overlay after the neural consensus (fork cells 13-29, ICEBERG+GLACIER fusion)",
    "G1": "Engine 1's ranked lists, replaced by our own pipeline's (029a) lists (graft, not removal)",
    "G1R1": "G1 (our 029a lists in place of Engine 1's) minus the PubChem channel",
    "G1R2": "G1 (our 029a lists in place of Engine 1's) minus Engine 2",
}
G1_SOURCES = ["bindewald/casmi26-artifacts", "bindewald/casmi26-code", "bindewald/casmi26-models",
              "bindewald/casmi26-libext", "bindewald/casmi26-db-np"]  # fmt: skip


def _sub(text: str, old: str, new: str, where: str) -> str:
    n = text.count(old)
    assert n >= 1, f"{where}: pattern not found: {old[:60]!r}"
    return text.replace(old, new)


def apply_ablation(orig: list[dict], probe: str) -> None:
    """Edit the fork cells (``orig`` = original order) in place for removal probe ``probe``."""
    import ast
    import base64
    import hashlib

    src = lambda c: "".join(c["source"])  # noqa: E731
    put = lambda c, t: c.__setitem__("source", t.splitlines(keepends=True))  # noqa: E731
    for i in FORK_SKIP.get(probe, []):
        first = src(orig[i]).splitlines()[0][:100] if src(orig[i]) else ""
        assert orig[i]["cell_type"] == "code", i
        msg = f"# casmi {probe}: cell skipped (was: {first})\nprint('{probe}: cell {i} skipped')\n"
        put(orig[i], msg)
    for old, new, i in FORK_SUBS.get(probe, []):
        put(orig[i], _sub(src(orig[i]), old, new, f"fork cell {i}"))
    if probe in FROZEN_SUBS:
        c9 = src(orig[9])
        vals = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(c9).body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in ("FROZEN_B64", "FROZEN_SHA256")}  # fmt: skip
        raw = base64.b64decode(vals["FROZEN_B64"])
        assert hashlib.sha256(raw).hexdigest() == vals["FROZEN_SHA256"]
        fz = json.loads(raw)
        for old, new, i in FROZEN_SUBS[probe]:
            c = fz["cells"][i]
            t = _sub(src(c), old, new, f"frozen cell {i}")
            compile(t, f"frozen_{i}", "exec")
            put(c, t)
        raw2 = json.dumps(fz).encode()
        b64 = base64.b64encode(raw2).decode()
        assert c9.count(vals["FROZEN_B64"]) == 1 and c9.count(vals["FROZEN_SHA256"]) == 1
        c9 = c9.replace(vals["FROZEN_B64"], b64).replace(
            vals["FROZEN_SHA256"], hashlib.sha256(raw2).hexdigest()
        )
        put(orig[9], c9)
        # commit run executes the whole pipeline on the 12 visible molecules (tests the edit)
        c5 = _sub(src(orig[5]), "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'", "fork cell 5")
        put(orig[5], c5)
    for i, c in enumerate(orig):
        if c["cell_type"] == "code":
            compile(src(c), f"fork_cell_{i}", "exec")


ABLATE_NOTE = """# casmi (bindewald) private removal probe {probe}: 0.514 stack without one part

Private fork for a leaderboard probe. Base: the 031c control
(adityaraj0612/casmi26-exp355-0511-icegl-only, 0.514, via alexchilton's 78-arms copy, plus the
ICEBERG wheel fix). One change: {what} removed.
Purpose: measure what that part is worth on the public board. Not a final candidate.
"""

G1_NOTE = """# casmi (bindewald) private graft probe {probe}: 0.514 stack on our own candidate lists

Private fork for a leaderboard probe. Base: the 031c control (adityaraj0612/casmi26-exp355-0511-
icegl-only, 0.514, via alexchilton's 78-arms copy, plus the ICEBERG wheel fix). One change: Engine 1's
ranked lists are replaced by those of our own pipeline (029a, public 0.375), which runs in the
background from the cell before the pinned pipeline. Everything downstream is unchanged.
Purpose: is the stack's assembly or its main scorer the lever? Not a final candidate.
{extra}"""

CONTROL_NOTE = """# casmi (bindewald) private control {probe}: public 0.514 stack, unchanged

adityaraj0612/casmi26-exp355-0511-icegl-only (0.514) via alexchilton's 78-arms copy. The only edit
is an environment fix: ICEBERG's bundled RDKit wheel is swapped for one matching this interpreter.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--kernel", required=True, help="kernel slug under bindewald/")
    ap.add_argument("--probe", default="031a")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--budget", type=float, default=3000.0, help="LP seconds cap")
    ap.add_argument("--control", action="store_true", help="no LP: public stack + wheel fix only")
    ap.add_argument("--dcut", action="store_true", help="031b: Dcut rank fusion after the fusion")
    ap.add_argument(
        "--dcut-channel",
        action="store_true",
        help="031d: Dcut inserts DB isomers before the fusion",
    )
    ap.add_argument("--gl-neg", action="store_true", help="031f: GLACIER on [M-H]- (neg-only)")
    ap.add_argument(
        "--ablate",
        choices=sorted(ABLATIONS),
        default=None,
        help="removal probe on the control (R1 PubChem channel, R2 Engine 2, R3 generation, "
        "R4 external reference spectra, R5 all overlays)",
    )
    ap.add_argument(
        "--dcut-fuse",
        action="store_true",
        help="031h: Dcut ensemble as the third scorer in the same-formula fusion (031a with Dcut)",
    )
    ap.add_argument(
        "--insert-at",
        choices=["first", "last"],
        default="first",
        help="channel: after the group's first (031d) or last (031e) member",
    )
    ap.add_argument("--tally-fuse", action="store_true",
                    help="038a: Tally-L2 as the third scorer in the same-formula fusion (031a with Tally)")
    ap.add_argument("--org-lam", type=float, default=0.0,
                    help="038c: source-organism prior as a 4th score in the fusion at this weight (0 = off)")
    ap.add_argument("--g1-cfg", default="build/cfg_029a.json", help="G1: our pipeline cfg")
    a = ap.parse_args()

    nb_path = next(SRC.glob("*.ipynb"))
    nb = json.loads(nb_path.read_text())
    cells = nb["cells"]
    orig = list(cells)  # original indices (the dicts are shared with ``cells``)
    fi = [i for i, c in enumerate(cells) if "".join(c["source"]).startswith(FUSION_MARK)]
    assert len(fi) == 1, f"fusion cell not unique: {fi}"
    fusion = "".join(cells[fi[0]]["source"])
    assert fusion.count(OLD_CALL) == 1, "fusion call changed upstream"
    assert fusion.count(OLD_ICE) == 1, "ICEBERG package line changed upstream"
    fusion = fusion.replace(OLD_ICE, "_ice_pkg = _casmi_ice_wheels(str(_ice_hits[0].parent))")
    new_call = (
        "[_ice_out.get(_mid, {}), _gl_out.get(_mid, {}), _LP_OUT.get(_mid, {})], "
        "[0.5, 0.5, _LP_LAM]"
    )
    if a.gl_neg:
        assert fusion.count(OLD_GL) == 1, "GLACIER call changed upstream"
        fusion = fusion.replace(OLD_GL, NEW_GL)
    if a.ablate:
        a.control = True  # removal probes start from the 031c control
    if a.org_lam > 0:  # 038c: organism prior as a 4th score dict
        new_call = (
            "[_ice_out.get(_mid, {}), _gl_out.get(_mid, {}), _LP_OUT.get(_mid, {}), "
            "_ORG_OUT.get(_mid, {})], [0.5, 0.5, _LP_LAM, _ORG_LAM]"
        )
    if not (a.control or a.dcut or a.dcut_channel or a.gl_neg):
        fusion = fusion.replace(OLD_CALL, new_call)
    cells[fi[0]]["source"] = fusion.splitlines(keepends=True)
    src = (ROOT / "casmi/fork_overlay.py").read_text()
    lp = LP_CELL.format(probe=a.probe, lam=a.lam, budget=a.budget, src=src)
    if a.dcut_fuse:  # same cell, Dcut ensemble instead of Learned Physics; [M+H]+/[M+Na]+ only
        for old, new in DCUT_FUSE_SUBS:
            assert old in lp, old
            lp = lp.replace(old, new, 1)  # first hit: the cell text precedes the inlined source
    if a.tally_fuse:  # same cell, Tally instead of Learned Physics; all spectra
        for old, new in TALLY_FUSE_SUBS:
            assert old in lp, old
            lp = lp.replace(old, new, 1)
    if a.org_lam > 0:  # 038c: organism scores computed in the same cell, after the Tally / LP part
        lp += ORG_CELL_TAIL.format(lam=a.org_lam)
    compile(lp, "lp_cell", "exec")  # syntax check of the generated cell
    lp_cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
               "source": lp.splitlines(keepends=True)}  # fmt: skip
    ice_cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": ICE_CELL.splitlines(keepends=True)}  # fmt: skip
    text = (
        GLNEG_NOTE + "\nAlso (031g): " + DCH_NOTE.split("One change: ")[1]
        if a.gl_neg and a.dcut_channel
        else GLNEG_NOTE
        if a.gl_neg
        else G1_NOTE
        if (a.ablate or "").startswith("G1")
        else ABLATE_NOTE
        if a.ablate
        else CONTROL_NOTE
        if a.control
        else DCUT_NOTE
        if a.dcut
        else DCH_NOTE
        if a.dcut_channel
        else DCUT_FUSE_NOTE
        if a.dcut_fuse
        else TALLY_FUSE_NOTE
        if a.tally_fuse
        else NOTE
    ).format(probe=a.probe, lam=a.lam, what=ABLATIONS.get(a.ablate or "", ""),
             extra=f"Also removed: {ABLATIONS[a.ablate[2:]]}.\n" if (a.ablate or "")[:2] == "G1"
             and len(a.ablate) > 2 else "")
    note = {"cell_type": "markdown", "metadata": {},
            "source": text.splitlines(keepends=True)}  # fmt: skip
    if a.dcut:
        dc = DCUT_CELL.format(probe=a.probe, lam=a.lam, budget=a.budget, src=src)
        compile(dc, "dcut_cell", "exec")
        dc_cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": dc.splitlines(keepends=True)}  # fmt: skip
        cells.insert(fi[0] + 1, dc_cell)  # after the public fusion
    elif a.dcut_channel:
        ch = DCH_CELL.format(probe=a.probe, budget=a.budget, src=src, insert_at=a.insert_at)
        compile(ch, "dch_cell", "exec")
        cells.insert(fi[0], {"cell_type": "code", "metadata": {}, "execution_count": None,
                             "outputs": [], "source": ch.splitlines(keepends=True)})  # fmt: skip
    elif not (a.control or a.gl_neg):
        cells.insert(fi[0], lp_cell)
    if a.gl_neg:  # combinable with --dcut-channel (probe 031g)
        compile(GLNEG_CELL, "glneg_cell", "exec")
        gl_cell = GLNEG_CELL.splitlines(keepends=True)
        cells.insert(fi[0], {"cell_type": "code", "metadata": {}, "execution_count": None,
                             "outputs": [], "source": gl_cell})  # fmt: skip
    cells.insert(fi[0], ice_cell)
    if a.ablate:
        apply_ablation(orig, a.ablate)
    if (a.ablate or "").startswith("G1"):  # launch our pipeline just before the frozen pipeline (fork cell 12)
        cfg = (ROOT / a.g1_cfg).read_text().strip()
        json.loads(cfg)
        g1 = G1_CELL.format(probe=a.probe, g1=G1_DIR, runner=G1_RUNNER, cfg=cfg)
        compile(g1, "g1_cell", "exec")
        compile(G1_RUNNER, "g1_runner", "exec")
        at = next(i for i, c in enumerate(cells) if c is orig[12])
        cells.insert(at, {"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": g1.splitlines(keepends=True)})  # fmt: skip
    cells.insert(0, note)

    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    meta.update(
        id=f"bindewald/{a.kernel}",
        title=a.kernel,
        code_file=f"{a.kernel}.ipynb",
        is_private=True,
        keywords=[],
    )
    meta.pop("id_no", None)
    meta["dataset_sources"] = (
        list(meta["dataset_sources"])
        + [
            "bindewald/casmi26-icewheels",
        ]
        + (
            []
            if a.control or (a.gl_neg and not a.dcut_channel)
            else ["bindewald/casmi26-code", "bindewald/casmi26-models"]
        )
        + (["bindewald/casmi26-artifacts"] if a.dcut_channel else [])
        + (["bindewald/casmi26-tally"] if a.tally_fuse else [])
        + (["bindewald/casmi26-organism"] if a.org_lam > 0 else [])
        + (G1_SOURCES if (a.ablate or "").startswith("G1") else [])
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.kernel}.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: {len(cells)} cells, control {a.control}")


if __name__ == "__main__":
    main()
