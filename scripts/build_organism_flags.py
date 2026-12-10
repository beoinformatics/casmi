"""Source-organism flags per structure (10 Dec; user idea: plant natural products).

COCONUT's `organisms` field (names of the organisms a compound was isolated from, from the
isolation literature via its source databases) is mapped to NCBI Taxonomy (public domain,
data/external/ncbi_taxonomy/{names,nodes}.dmp): exact scientific name or synonym, else the genus
(first word). Each organism's lineage gives its group: plant (Viridiplantae 33090), fungus (Fungi
4751), bacterium (Bacteria 2), animal (Metazoa 33208), other. Per structure (standard InChIKey
first block): has_org, n_org, and has_plant / has_fungus / has_bacterium / has_animal.

    python scripts/build_organism_flags.py   # -> artifacts/db/organism_flags.parquet
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

TAX = "data/external/ncbi_taxonomy"
GROUPS = {33090: "plant", 4751: "fungus", 2: "bacterium", 33208: "animal"}


def load_taxonomy():
    names: dict[str, int] = {}
    sci: dict[str, int] = {}
    with open(f"{TAX}/names.dmp") as f:
        for line in f:
            p = line.split("\t|\t")
            tid, name, cls = int(p[0]), p[1].strip().lower(), p[3].rstrip("\t|\n").strip()
            if cls == "scientific name":
                sci[name] = tid
            elif cls in ("synonym", "equivalent name", "genbank synonym", "includes"):
                names.setdefault(name, tid)
    names.update(sci)  # scientific names win
    parent = {}
    with open(f"{TAX}/nodes.dmp") as f:
        for line in f:
            p = line.split("\t|\t")
            parent[int(p[0])] = int(p[1])
    return names, parent


def group_of(tid: int, parent: dict, cache: dict) -> str:
    if tid in cache:
        return cache[tid]
    seen, t, g = [], tid, "other"
    for _ in range(60):
        seen.append(t)
        if t in GROUPS:
            g = GROUPS[t]
            break
        nxt = parent.get(t)
        if nxt is None or nxt == t:
            break
        t = nxt
    for s in seen:
        cache[s] = g
    return g


def main() -> None:
    t0 = time.time()
    names, parent = load_taxonomy()
    print(f"taxonomy: {len(names):,} names, {len(parent):,} nodes ({time.time() - t0:.0f}s)", flush=True)
    c = pd.read_csv("data/external/coconut/coconut_csv-11-2026.csv",
                    usecols=["standard_inchi_key", "organisms"])  # fmt: skip
    c = c[c.organisms.notna() & (c.organisms.str.len() > 0)]
    c["k"] = c.standard_inchi_key.str[:14]
    cache: dict[int, str] = {}
    org_group: dict[str, str] = {}
    hit_exact = hit_genus = miss = 0
    rows = []
    for k, raw in zip(c.k, c.organisms, strict=True):
        gs = set()
        orgs = [o.strip() for o in str(raw).split("|") if o.strip()]
        for o in orgs:
            if o not in org_group:
                key = o.lower()
                tid = names.get(key)
                if tid is not None:
                    hit_exact += 1
                else:
                    tid = names.get(key.split()[0]) if key.split() else None
                    if tid is not None:
                        hit_genus += 1
                    else:
                        miss += 1
                org_group[o] = group_of(tid, parent, cache) if tid is not None else "unmapped"
            gs.add(org_group[o])
        rows.append((k, len(orgs), *(g in gs for g in ("plant", "fungus", "bacterium", "animal", "other", "unmapped"))))
    d = pd.DataFrame(rows, columns=["ik14_std", "n_org", "has_plant", "has_fungus", "has_bacterium",
                                    "has_animal", "has_other", "has_unmapped"])  # fmt: skip
    d = d.groupby("ik14_std").agg({"n_org": "max", **{x: "max" for x in d.columns[2:]}}).reset_index()
    d["has_org"] = True
    d.to_parquet("artifacts/db/organism_flags.parquet")
    n = len(org_group)
    print(f"organism names {n:,}: exact {hit_exact:,}, genus fallback {hit_genus:,}, unmapped {miss:,}")
    print(f"structures with an organism: {len(d):,}; share with plant {d.has_plant.mean():.1%}, fungus "
          f"{d.has_fungus.mean():.1%}, bacterium {d.has_bacterium.mean():.1%}, animal {d.has_animal.mean():.1%}, "
          f"only unmapped {(d.has_unmapped & ~d[['has_plant','has_fungus','has_bacterium','has_animal','has_other']].any(axis=1)).mean():.1%}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
