"""Learned cross-polarity matcher (scripts/train_crosspol.py) on the validation queries of
scripts/crosspol_eval.py: same queries (>= 1 negative spectrum), query rows and the answer's
negative references removed, negative query spectra vs positive references in the +-10 ppm window,
per structure max over pairs. Score = embedding cosine. Ties count against the answer.
Rule-based reference (crosspol_eval, same queries): shifted cosine top-1 0.566 / MRR 0.716,
distance space diff20 0.590 / 0.723. Shares 0-1, higher better.

    python scripts/crosspol_model_eval.py --model artifacts/models/crosspol_v1/model.pt
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402

from casmi.candidates.library import SpectralLibrary, cosine_greedy  # noqa: E402
from casmi.models import featurize as feat  # noqa: E402
from casmi.models.encoders import EncoderConfig, SpectrumEncoder  # noqa: E402


class Embedder:
    """Embeds library rows with a cross-polarity matcher checkpoint (top-n_peaks peaks, the
    metadata the trainer used: adduct, mode, instrument family, CE, precursor m/z)."""

    def __init__(self, lib: SpectralLibrary, ck: dict):
        self.lib, self.P = lib, ck.get("n_peaks", 64)
        self.net = SpectrumEncoder(EncoderConfig(**ck["cfg"]))
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        cols = ["instrument_type", "collision_energy_ev"]
        tr = pq.read_table("data/raw/train.parquet", columns=cols)
        inst = list(tr.column("instrument_type").to_pandas())
        ce = list(tr.column("collision_energy_ev").to_pandas())
        for p in ("artifacts/library_ext_massbank", "artifacts/library_ext_gnps"):
            e = pd.read_parquet(f"{p}/meta.parquet", columns=["instrument", "ce_ev"])
            inst += list(e.instrument)
            ce += list(e.ce_ev)
        self.inst = np.array([feat.INSTRUMENTS.index(feat.instrument_family(x)) for x in inst])
        self.ce = pd.to_numeric(pd.Series(ce), errors="coerce").fillna(-1.0).to_numpy(np.float32)
        ad = lib.meta.adduct.map(feat.ADDUCT_INDEX).fillna(feat.ADDUCT_INDEX["other"])
        self.add = ad.to_numpy(int)
        self.mode = (lib.mode == "negative").astype(int)
        prec = lib.meta.precursor_mz.to_numpy(np.float32).copy()
        miss = np.isnan(prec)
        prec[miss] = lib.mass_arr[miss] + np.where(self.mode[miss] == 1, -1, 1) * 1.007276
        self.prec = prec
        self.piece = bool(ck["cfg"].get("piece_input", False))
        if self.piece:
            from train_crosspol import carriers_of

            self.carriers = carriers_of(self.add, self.mode)

    def __call__(self, rows) -> np.ndarray:
        rows, P = np.asarray(rows, int), self.P
        pk = np.zeros((len(rows), P, 2), np.float32)
        mask = np.zeros((len(rows), P), bool)
        for i, r in enumerate(rows):
            mz, it = self.lib.spectrum(int(r))
            if len(it) > P:
                k = np.sort(np.argsort(-it)[:P])
                mz, it = mz[k], it[k]
            pk[i, : len(mz), 0], pk[i, : len(mz), 1] = mz, it
            mask[i, : len(mz)] = True
        t = lambda x: torch.from_numpy(np.asarray(x))  # noqa: E731
        car = t(self.carriers[rows]) if self.piece else None
        with torch.no_grad():
            out = self.net(t(pk), t(mask), t(self.add[rows]), t(self.mode[rows]),
                           t(self.inst[rows]), t(self.ce[rows]), t(self.prec[rows]),
                           car)  # fmt: skip
        return out.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/models/crosspol_v1/model.pt")
    ap.add_argument("--big", type=int, default=0,
                    help="N > 0: up to N validation structures of all splits (any with negative "
                         "spectra in train and positive references), grouped by split")  # fmt: skip
    a = ap.parse_args()
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    split_of = {}
    if a.big:  # query = up to 3 negative train spectra of a validation structure
        st = pd.read_parquet("artifacts/splits/structures.parquet")
        split_of = dict(zip(st.ik14, st.split, strict=True))
        ik_main = pd.Series(lib.ik14_arr[: lib.n_main])
        neg_main = np.flatnonzero(ik_main.isin(split_of).to_numpy()
                                  & (lib.mode[: lib.n_main] == "negative") & (lib.n[: lib.n_main] > 0))  # fmt: skip  # noqa: E501
        has_pos = set(lib.ik14_arr[(lib.mode == "positive") & (lib.n > 0)])
        g = pd.Series(neg_main).groupby(lib.ik14_arr[neg_main])
        rs = np.random.default_rng(1)
        keys = sorted(k for k in g.groups if k in has_pos)
        keys = list(rs.choice(keys, min(a.big, len(keys)), replace=False))
        qr, answers = {}, {}
        for k in keys:
            r = g.get_group(k).to_numpy()
            qr[k] = (np.sort(rs.choice(r, min(3, len(r)), replace=False)),)
            answers[k] = {k}
        negq = set(qr)
        print(f"big set: {len(keys)} validation structures with negative spectra and positive refs")
    else:
        w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet")
        w = w.drop_duplicates(["qid", "ik14"])
        answers = w[w.is_answer].groupby("qid").ik14.apply(set).to_dict()
        meta = w.groupby("qid").spec_meta.first().map(json.loads)
        negq = {q for q, m in meta.items() if "negative" in m["modes"] and answers.get(q)}
        qr = query_rows(negq)
    emb = Embedder(lib, ck)
    prec = emb.prec
    rows = []
    for q in sorted(negq & set(qr)):
        qrows = qr[q][0]
        mix = "all negative" if (lib.mode[qrows] == "negative").all() else "mixed"
        if a.big:
            mix = split_of[q]
        nq = [int(r) for r in qrows if lib.mode[r] == "negative"]
        win = lib.window_rows(float(lib.mass_arr[qrows[0]]), 10.0)
        win = win[(lib.mode[win] == "positive") & ~np.isin(win, qrows)]
        if len(win) == 0:
            continue
        ik = lib.ik14_arr[win]
        rng = np.random.default_rng(0)  # same per-structure subsample as crosspol_eval
        keep = []
        for k in np.unique(ik):
            rr = win[ik == k]
            keep.append(rng.choice(rr, 32, replace=False) if len(rr) > 32 else rr)
        win = np.concatenate(keep)
        ik = lib.ik14_arr[win]
        s = (emb(win) @ emb(nq).T).max(axis=1)
        cb = np.array([max(max(cosine_greedy(*lib.spectrum(n), *lib.spectrum(int(x))),
                               cosine_greedy(*lib.spectrum(n), lib.spectrum(int(x))[0]
                                             + (prec[n] - prec[x]), lib.spectrum(int(x))[1]))
                           for n in nq) for x in win])  # fmt: skip
        per_m = pd.Series(s).groupby(ik).max()
        per_c = pd.Series(cb).groupby(ik).max()
        ans = answers[q]
        for v, per in (("learned", per_m), ("shifted cosine", per_c),
                       ("learned + shifted cosine", per_m + per_c)):  # fmt: skip
            is_a = per.index.isin(list(ans))
            r = {"q": q, "mix": mix, "v": v, "has_ref": bool(is_a.any())}
            if is_a.any():
                rk = 1 + int((per[~is_a] >= per[is_a].max()).sum())
                r |= {"top1": rk == 1, "mrr": 1 / rk if rk <= 25 else 0.0}
            rows.append(r)
    d = pd.DataFrame(rows)
    h = d[d.has_ref]
    print(f"learned matcher {a.model} (epoch {ck.get('epoch')}): {h.q.nunique()} queries with refs")
    print("shares 0-1, higher better")
    hh = pd.concat([h, h.assign(mix="all")])
    t = hh.groupby(["mix", "v"], sort=False)[["top1", "mrr"]].mean()
    t["n"] = hh.groupby(["mix", "v"], sort=False).size()
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
