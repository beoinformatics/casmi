"""Build ablation variants of the public 0.488 reference notebook (diagnostic only).

    python scripts/ref_ablation.py --variant no_pubchem --out build/ref488_nopc
    python scripts/ref_ablation.py --variant no_engine2 --out build/ref488_noeng
    python scripts/ref_ablation.py --variant no_forward,no_pubchem --out build/ref488_fwd_pc

The reference (``bindewald/casmi26-ref-488`` = zz3t3rn41/casmi26-peaks-to-structures-v2, unchanged)
runs a frozen base pipeline embedded as base64 (outer cell 8, ``FROZEN_B64`` + ``FROZEN_SHA256``).
An ablation removes the ``try:`` block that runs one channel's subprocess, so the channel's
dict stays ``{}`` (every consumer reads it with ``.get``), re-encodes the frozen notebook and
updates its pinned hash. ``no_forward`` sets the ICEBERG / GLACIER / N1 scoring budgets of
frozen cell 41 to 1 s (imports kept, because cells 45/49/52 call gl_fuse / ice_fuse).
Variants combine with commas. Nothing else changes.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path

SRC = Path("data/external/notebooks/zz3t3rn41_casmi26-peaks-to-structures-v2_1118")
NB = SRC / "casmi26-peaks-to-structures-v2.ipynb"
# frozen cell index -> the name of the dict its subprocess fills
VARIANTS = {"no_pubchem": (34, "PC"), "no_engine2": (32, "ENG"), "no_forward": (41, None)}


def drop_channel(src: str, name: str) -> str:
    """Replace the top-level try-block that follows ``name = {}`` with ``pass``."""
    tree = ast.parse(src)
    body = tree.body
    for i, node in enumerate(body):
        if (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None) == name
            and isinstance(node.value, ast.Dict)
            and not node.value.keys
        ):
            tries = [n for n in body[i + 1 :] if isinstance(n, ast.Try)]
            assert tries, f"no try-block after {name} = {{}}"
            t = tries[0]
            lines = src.splitlines(keepends=True)
            start, end = t.lineno - 1, t.end_lineno
            return "".join(
                [
                    *lines[:start],
                    f"pass  # ABLATION: {name} channel disabled (diagnostic)\n",
                    *lines[end:],
                ]
            )
    raise AssertionError(f"{name} = {{}} not found")


FWD_PATCHES = [  # frozen cell 41: forward-model scoring budgets -> 1 s (imports/setup unchanged)
    (
        "GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0,"
        " changed_vs_ice_top1=0), 1.0, 4000",
        "GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0,"
        " changed_vs_ice_top1=0), 1.0, 1  # ABLATION",
    ),
    ("N1_BUDGET = 1200.0 if IS_RERUN else 600.0", "N1_BUDGET = 1.0  # ABLATION"),
]


def tiny_forward_budgets(src: str) -> str:
    """ICEBERG / GLACIER / N1 keep their imports and setup (later cells call gl_fuse/ice_fuse)
    but get a 1 s scoring budget, so they score (almost) nothing and the ranker order stays."""
    for old, new in FWD_PATCHES:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return "ICE_BUDGET = 1  # ABLATION: forward models get a 1 s budget (diagnostic)\n" + src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, help=f"comma list of {sorted(VARIANTS)}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    variants = args.variant.split(",")
    assert all(v in VARIANTS for v in variants), variants
    nb = json.loads(NB.read_text())
    c8 = "".join(nb["cells"][8]["source"])
    tree = ast.parse(c8)
    lit = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in (
            "FROZEN_B64",
            "FROZEN_SHA256",
        ):
            lit[node.targets[0].id] = ast.literal_eval(node.value)
    raw = base64.b64decode(lit["FROZEN_B64"])
    assert hashlib.sha256(raw).hexdigest() == lit["FROZEN_SHA256"]
    frozen = json.loads(raw)
    for v in variants:
        cell_i, name = VARIANTS[v]
        cell = frozen["cells"][cell_i]
        src = "".join(cell["source"])
        new_src = tiny_forward_budgets(src) if name is None else drop_channel(src, name)
        cell["source"] = new_src.splitlines(keepends=True)
    new_raw = json.dumps(frozen, indent=1, ensure_ascii=False).encode()
    new_b64 = base64.b64encode(new_raw).decode()
    new_sha = hashlib.sha256(new_raw).hexdigest()
    assert c8.count(lit["FROZEN_B64"]) == 1 and c8.count(lit["FROZEN_SHA256"]) == 1
    c8 = c8.replace(lit["FROZEN_B64"], new_b64).replace(lit["FROZEN_SHA256"], new_sha)
    nb["cells"][8]["source"] = c8.splitlines(keepends=True)
    slug = "casmi26-ref-" + "-".join(v.replace("no_", "no") for v in variants)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    meta.update(id=f"bindewald/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True)
    meta.pop("id_no", None)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(
        f"{args.variant}: frozen cells {[VARIANTS[v][0] for v in variants]} patched,"
        f" sha {new_sha[:12]} -> {out} (kernel bindewald/{slug})"
    )


if __name__ == "__main__":
    main()
