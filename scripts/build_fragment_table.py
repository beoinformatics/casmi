"""Count, per fragment identity, how often it is seen as an ion across training molecules.

Step 3 of meta/plan_phantom_ions.md (collection only; rates and back-off come later). Every
spectrum is classified against its own structure's fragments with casmi.fragtable.observe:
clean peaks credit one identity, shared peaks credit nobody and are written out as records for
a later split-credit pass, isotope-suspect peaks never count, unobserved is always unambiguous.

Counting unit: structures are the tasks, with at most --per-structure spectra per structure and
polarity, so compounds with hundreds of spectra do not dominate. Na/K adduct spectra are left
out (their cation ions sit at other masses). Validation structures are excluded.

Output (artifacts/fragtable/):
  fragments/part_BB.parquet   one row per key, split by key into BUCKETS files: kind (ident /
                      loss / site, casmi.fragtable), polarity,
                      depth, key string. loss and site rows sum the per-spectrum statuses of the
                      molecule's identities that share the key (n_mol counts structures once):
      n_mol, n_spec           structures / spectra with the piece in range
      n_unobs, n_clean, n_shared, n_iso   spectra by status
      n_ctl                   spectra where a control ion (+0.05 Da) matches: chance rate
      kc_m3..kc_p3, ks_m3..ks_p3   clean / shared peaks per H shift
      int_clean, int_shared   observed intensity share (shared: unsplit)
      w_share, mult           predicted weight share (bond table), fragment rows
      e{b}_spec, e{b}_clean, e{b}_unobs   the same per energy bin b (0 = CE unknown,
                              1..4 = energy per mode < 8, 8-15, 15-27, >= 27 meV): a deeper
                              piece forms from what is left after the first cut
  shared/*.parquet    one row per contender of a shared peak (row, mz, share, key, k, w)

Resumable: parts/ holds finished chunks; rerun to continue, --merge-only to rebuild the table.

  python scripts/build_fragment_table.py --structures 20000 --workers 4
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from casmi.bondtable import energy_per_dof
from casmi.candidates.library import SpectralLibrary
from casmi.fragtable import context_keys, identities, key_hash, observe
from casmi.physics import PhysicsScorer

X_CUTS = (8.0, 15.0, 27.0)
KN = ["m3", "m2", "m1", "0", "p1", "p2", "p3"]
SKIP_ADDUCTS = ("[M+Na]+", "[M+K]+")
_SC = None


def e_bin(x: float) -> int:
    return 0 if not np.isfinite(x) else 1 + int(np.searchsorted(X_CUTS, x, side="right"))


def init(phys: str) -> None:
    global _SC
    _SC = PhysicsScorer(
        f"{phys}/bond_barriers",
        bond_table=f"{phys}/bond_table_x.parquet",
        variants=f"{phys}/variants.json",
        cache_size=2,
    )


def one_structure(job):
    """(ik14, fragment rows DataFrame | None, shared-record DataFrame | None)."""
    ik14, smiles, spectra = job
    t = _SC.table(smiles)
    if t is None or not len(t.mass):
        return ik14, None, None
    names, lid = np.unique(identities(t), return_inverse=True)
    depth = np.full(len(names), 99)
    np.minimum.at(depth, lid, t.depth)
    heavy = np.zeros(len(names), np.int64)
    heavy[lid] = [len(t.fr.atoms[k]) for k in t.keep]
    # loss / site key per identity: from its first fragment row
    loss_r, site_r, nl_r = context_keys(t)
    first = np.unique(lid, return_index=True)[1]
    site_of = [site_r[f] for f in first]
    ctx = {"loss": (np.array(loss_r, object)[first], np.array(nl_r)[first])}
    acc: dict = {}
    shared = []
    for row, mz, it, positive, prec, ce in spectra:
        sign, pol = (1.0, "+") if positive else (-1.0, "-")
        x = energy_per_dof(ce, prec, t.n_all)
        w = _SC.weights(t, smiles, x, sign, ce)
        ob = observe(t.mass, lid, w, mz, np.asarray(it, float) ** 2, sign, prec)
        if ob is None:
            continue
        a = acc.setdefault(pol, np.zeros((len(names), 23 + 15)))
        i, b = ob.ids, e_bin(x)
        a[i, 0] += 1  # n_spec
        for s in range(4):  # n_unobs, n_clean, n_shared, n_iso
            a[i[ob.status == s], 1 + s] += 1
        a[i, 5] += ob.control
        a[i, 6:13] += ob.k_clean
        a[i, 13:20] += ob.k_shared
        a[i, 20] += ob.int_clean
        a[i, 21] += ob.int_shared
        a[i, 22] += ob.w_share
        a[i, 23 + 3 * b] += 1
        a[i[ob.status == 1], 24 + 3 * b] += 1
        a[i[ob.status == 0], 25 + 3 * b] += 1
        mult = acc.setdefault(pol + "mult", np.zeros(len(names)))
        mult[i] = ob.mult
        for p, sh, loc, k, cw in ob.shared:
            shared.append((row, p, sh, key_hash(pol, int(depth[loc]), names[loc]), k, cw))
    frames = []
    for pol in "+-":
        if pol not in acc:
            continue
        a = acc[pol]
        use = np.flatnonzero(a[:, 0] > 0)
        d = pd.DataFrame(a[use], columns=COLS)
        d.insert(0, "key", [key_hash(pol, int(depth[j]), names[j]) for j in use])
        d.insert(1, "pol", pol)
        d.insert(2, "depth", depth[use])
        d.insert(3, "n_heavy", heavy[use])
        d.insert(4, "ident", names[use])
        d.insert(5, "n_mol", 1)
        d.insert(6, "mult", acc[pol + "mult"][use])
        frames.append(d.assign(kind="ident"))
        base = d.drop(columns=["key", "ident", "n_heavy"])
        rep = np.array([len(site_of[j]) for j in use])
        sites = base.loc[base.index.repeat(rep)].assign(
            ident=[x for j in use for x in site_of[j]], n_heavy=0
        )
        loss_s, loss_n = ctx["loss"]
        for kind, e in (
            ("loss", base.assign(ident=loss_s[use], n_heavy=loss_n[use])),
            ("site", sites),
        ):  # the same per-spectrum statuses under a coarser key
            e = e[e.ident != ""]
            if not len(e):
                continue
            g = e.groupby(["ident", "depth"], sort=False)
            e = g[["mult", *COLS]].sum().join(g[["pol", "n_heavy"]].first()).reset_index()
            e["n_mol"] = 1
            e["key"] = [
                key_hash(pol, int(dd), x, kind) for dd, x in zip(e.depth, e.ident, strict=True)
            ]
            frames.append(e.assign(kind=kind))
    sh = pd.DataFrame(shared, columns=["row", "mz", "share", "key", "k", "w"]) if shared else None
    return ik14, (pd.concat(frames) if frames else None), sh


COLS = (
    ["n_spec", "n_unobs", "n_clean", "n_shared", "n_iso", "n_ctl"]
    + [f"kc_{k}" for k in KN]
    + [f"ks_{k}" for k in KN]
    + ["int_clean", "int_shared", "w_share"]
    + [f"e{b}_{s}" for b in range(5) for s in ("spec", "clean", "unobs")]
)
SUMS = ["n_mol", "mult", *COLS]


def select_jobs(labels: str, structures: int, per_structure: int, seed: int) -> pd.DataFrame:
    """Spectra to count: no Na/K adducts, no validation structures, capped per structure."""
    con = duckdb.connect()
    con.execute("SET memory_limit='1GB'")
    skip = ", ".join(f"'{a}'" for a in SKIP_ADDUCTS)
    q = f"""
    WITH s AS (
      SELECT DISTINCT row, ik14, smiles, mode, ce, max_mz FROM '{labels}'
      WHERE adduct NOT IN ({skip})
        AND ik14 NOT IN (SELECT ik14 FROM 'artifacts/splits/structures.parquet')
    ), r AS (
      SELECT *, row_number() OVER (PARTITION BY ik14, mode ORDER BY hash(row + {seed})) AS rn
      FROM s
    )
    SELECT row, ik14, smiles, mode, ce, max_mz FROM r WHERE rn <= {per_structure}
    """
    t = con.execute(q).df()
    iks = np.sort(t.ik14.unique())
    if structures and structures < len(iks):
        iks = np.random.default_rng(seed).choice(iks, structures, replace=False)
        t = t[t.ik14.isin(set(iks))]
    return t


def flush(frames, shared, done, parts: Path, n: int) -> None:
    if frames:
        d = pd.concat(frames)
        g = d.groupby("key", sort=False)
        meta = g[["kind", "pol", "depth", "n_heavy", "ident"]].first()
        out = g[SUMS].sum().join(meta).reset_index()
        out.to_parquet(parts / f"part_{n:05d}.parquet")
    if shared:
        pd.concat(shared).to_parquet(parts.parent / "shared" / f"shared_{n:05d}.parquet")
    (parts / f"done_{n:05d}.txt").write_text("\n".join(done))


BUCKETS = 64


def merge(out: Path) -> None:
    """Parts -> fragments/part_BB.parquet, one row per key. Two passes so no step has to hold
    all keys (a single GROUP BY over ~215M rows spilled 34 GB and failed, 2026-11-21): split the
    rows into BUCKETS by key, then group each bucket on its own."""
    import shutil

    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET threads=2")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{out / 'tmp'}'")
    con.execute("SET max_temp_directory_size='8GiB'")
    split, dest = out / "buckets", out / "fragments"
    shutil.rmtree(split, ignore_errors=True)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir()
    t0 = time.time()
    # split part by part in Python: one part file in memory at a time
    import pyarrow.parquet as pq

    for i, f in enumerate(sorted((out / "parts").glob("part_*.parquet"))):
        t = pq.read_table(f)
        b = t.column("key").to_numpy() % BUCKETS
        for j in np.unique(b):
            d = split / f"b={j}"
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(t.filter(b == j), d / f"{i:05d}.parquet")
    print(f"  split into {BUCKETS} buckets, {time.time() - t0:.0f} s", flush=True)
    sums = ", ".join(f"sum({c}) AS {c}" for c in SUMS)
    for b in range(BUCKETS):
        src = split / f"b={b}"
        if not src.exists():
            continue
        con.execute(
            f"""COPY (
              SELECT key, any_value(kind) AS kind, any_value(pol) AS pol,
                     any_value(depth) AS depth, any_value(n_heavy) AS n_heavy,
                     any_value(ident) AS ident, {sums}
              FROM read_parquet('{src}/*.parquet') GROUP BY key
            ) TO '{dest}/part_{b:02d}.parquet' (FORMAT parquet)"""
        )
        if b % 16 == 15:
            print(f"  merged {b + 1}/{BUCKETS} buckets, {time.time() - t0:.0f} s", flush=True)
    shutil.rmtree(split)
    f = f"'{dest}/part_*.parquet'"
    n, mols = con.execute(
        f"SELECT count(*), max(n_mol) FROM read_parquet({f}) WHERE kind = 'ident'"
    ).fetchone()
    print(f"{n} identities; most common in {mols:.0f} structures")
    print(
        con.execute(
            f"""SELECT kind, pol, depth, count(*) AS keys, sum((n_mol >= 20)::int) AS seen20,
                 round(sum(CASE WHEN n_mol >= 20 THEN w_share END) / sum(w_share), 3) AS w_seen20,
                 round(sum(n_clean) / sum(n_spec), 4) AS clean,
                 round(sum(n_shared) / sum(n_spec), 4) AS shared_only,
                 round(sum(n_unobs) / sum(n_spec), 4) AS unobserved,
                 round(sum(n_ctl) / sum(n_spec), 4) AS chance
               FROM read_parquet({f}) GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"""
        )
        .df()
        .to_string(index=False)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="artifacts/cleave/labels_all.parquet")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--structures", type=int, default=20000, help="0 = all")
    ap.add_argument("--per-structure", type=int, default=4, help="spectra per polarity")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=250, help="structures per part file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/fragtable")
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    (out / "shared").mkdir(exist_ok=True)
    if not a.merge_only:
        t = select_jobs(a.labels, a.structures, a.per_structure, a.seed)
        done = {x for f in parts.glob("done_*.txt") for x in f.read_text().split()}
        t = t[~t.ik14.isin(done)]
        print(
            f"{t.ik14.nunique()} structures, {len(t)} spectra to do ({len(done)} done)", flush=True
        )
        lib = SpectralLibrary("artifacts/library")

        def jobs():
            for ik, g in t.groupby("ik14", sort=False):
                spectra = []
                for r, mode, ce, prec in zip(g.row, g["mode"], g.ce, g.max_mz, strict=True):
                    mz, it = lib.spectrum(r)
                    spectra.append(
                        (
                            int(r),
                            np.array(mz, float),
                            np.array(it, float),
                            mode == "positive",
                            prec,
                            ce,
                        )
                    )
                yield ik, g.smiles.iloc[0], spectra

        n0 = len(list(parts.glob("done_*.txt")))
        frames, shared, fin, t0 = [], [], [], time.time()
        with Pool(a.workers, initializer=init, initargs=(a.phys,)) as pool:
            for i, (ik, d, sh) in enumerate(pool.imap_unordered(one_structure, jobs(), 4), 1):
                fin.append(ik)
                if d is not None:
                    frames.append(d)
                if sh is not None:
                    shared.append(sh)
                if i % a.chunk == 0:
                    flush(frames, shared, fin, parts, n0 + i // a.chunk)
                    frames, shared, fin = [], [], []
                    print(f"  {i} structures, {time.time() - t0:.0f} s", flush=True)
        flush(frames, shared, fin, parts, n0 + 10**4)
    merge(out)


if __name__ == "__main__":
    main()
