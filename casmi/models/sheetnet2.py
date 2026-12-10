"""SheetNet v2 (8 Dec): SheetNet plus
  - an intensity-quantile feature per peak token (rank within its spectrum, 0..1),
  - a mass-defect channel in the pairwise attention bias (signed defect of the m/z difference,
    0.01 Da bins), next to the integer difference,
  - cell -> peak cross-attention: each cell attends over its spectrum's token states (after the
    transformer), with a learned bias on the distance between the cell's anchor mass (the piece's
    neutral mass, or the child piece's for a containment cell) and each token's neutral mass,
  - H-aware pieces (compositions with H; counts include H when the store has it),
  - scores divided by the union size and a learned temperature (calibration).

The judge sees [summary h, cross-attention context, piece embeddings]. Interface as SheetNet:
``summarise`` / ``summarise_each`` return a Ctx (h plus token states), which ``judge`` and
``candidate_scores`` accept in place of h.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from casmi.models.sheetnet import N_BINS, N_DIFF, SheetNet, SheetNetConfig
from casmi.sheets import M_H_ATOM as M_H

N_DIST = 200  # |anchor - token| distance bins (Da), last bin = "far"


@dataclass
class SheetNet2Config(SheetNetConfig):
    n_counts: int = 10  # 9 heavy elements + H
    cross_dim: int = 64
    cross_chunk: int = 32768
    defect_diff_bins: int = 100
    # mass-defect-aware bins (user, 8 Dec): bin = round(m * (1 - k)) keeps bin edges in the gaps
    # between nominal masses (pool: 19.6 % of masses within 0.15 Da of an edge -> 0.8 % at k 6e-4)
    bin_slope: float = 0.0006
    # v5 (8 Dec): False = the judge sees no global spectrum summary (zeros in its place, same
    # weight shapes as v3): evidence only through cell -> peak cross-attention
    judge_h: bool = True
    # rung 3 (8 Dec): explicit +-H comb evidence per cell, computed directly (no attention): for
    # k in comb_k, the best peak at anchor + k * H within comb_ppm (intensity quantile, error / tol)
    comb: bool = False
    comb_k: tuple = (-1, 0, 1, 2, 3)
    comb_ppm: float = 20.0
    # Tally v2 (9 Dec): energy to the judge (scaled CE, unknown flag, piece log w, CE x log w);
    # step comb for pair cells (peak pair whose difference = the step's neutral loss + k * H);
    # fragment-annotation head (training only: will this piece show up as a peak?)
    energy_judge: bool = False
    step_k: tuple = ()
    annot_head: bool = False
    # Tally v3 (9 Dec): a second comb on diagonal cells, appended last (new judge columns start at
    # zero under partial init): extra H multiples (comb2_k) and named neutral losses from the
    # piece (comb2_losses, keys of NEUTRAL_LOSSES): the best peak at piece mass + k * H, or
    # piece mass - loss, within comb_ppm.
    comb2_k: tuple = ()
    comb2_losses: tuple = ()
    # Tally v3 (9 Dec, user): the matched peak's height relative to the base peak, sqrt(I / I_base),
    # beside the within-spectrum quantile (which normalises absolute heights away); one column per
    # comb offset (diag: comb_k + comb2; pair: comb_k for child and parent), appended last
    comb_rel: bool = False
    # Tally v3 (9 Dec, user): discriminative peaks. Within a scored group (training: truth + its
    # same-formula negatives; inference: the window), the share of candidates whose pieces +- kH
    # explain each peak; the judge gets 1 - share ("idf") of the matched peak per comb offset.
    # Measured 9 Dec: 83-89 % of explained intensity is shared by >= half of the rivals.
    comb_idf: bool = False
    # Tally v3 (9 Dec, user: "beyond mass matching"): the annotation head predicts the matched
    # peak's relative height sqrt(I / I_base) (soft BCE target) instead of presence only
    annot_height: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# monoisotopic neutral losses (Da) read off spectra by hand: rearrangements that no single bond
# cut produces (water, ammonia, carbon oxides, acids, methyl radical, sugars, sulfate, phosphate)
NEUTRAL_LOSSES = {
    "H2O": 18.010565, "2H2O": 36.021130, "NH3": 17.026549, "CO": 27.994915, "CO2": 43.989829,
    "CH2O2": 46.005480, "C2H4O2": 60.021129, "C2H2O": 42.010565, "CH4O": 32.026215,
    "CH3": 15.023475, "C6H10O5": 162.052824, "C5H8O4": 132.042259, "C6H10O4": 146.057909,
    "SO3": 79.956815, "HPO3": 79.966331,
}  # fmt: skip
DEFAULT_LOSSES = tuple(NEUTRAL_LOSSES)


def judge_in_layout(cfg) -> tuple[list[str], list[str]]:
    """Tags of the judges' first-layer input columns, in the order judge() concatenates them, so a
    checkpoint with another comb configuration can be mapped column by column (9 Dec)."""
    d, K = cfg.d, list(cfg.comb_k)
    g = lambda c: getattr(cfg, c, None)  # noqa: E731
    offs2 = [f"k{k}" for k in (g("comb2_k") or ())] + [f"L{n}" for n in (g("comb2_losses") or ())]
    comb = bool(g("comb"))
    rel, idf = comb and bool(g("comb_rel")), comb and bool(g("comb_idf"))
    diag = [f"d{i}" for i in range(4 * d)]
    pair = [f"p{i}" for i in range(6 * d)]
    if comb:
        diag += [f"q_k{k}" for k in K] + [f"c_k{k}" for k in K]
        pair += [f"child_q_k{k}" for k in K] + [f"child_c_k{k}" for k in K]
        pair += [f"parent_q_k{k}" for k in K] + [f"parent_c_k{k}" for k in K]
    if len(g("step_k") or ()):
        pair += ["step_q", "step_c"]
    if g("energy_judge"):
        diag += [f"en{i}" for i in range(4)]
        pair += [f"en{i}" for i in range(4)]
    diag += [f"q2_{o}" for o in offs2] + [f"c2_{o}" for o in offs2]
    for name, on in (("rel", rel), ("idf", idf)):
        if on:
            diag += [f"{name}_k{k}" for k in K] + [f"{name}_{o}" for o in offs2]
            pair += [f"child_{name}_k{k}" for k in K] + [f"parent_{name}_k{k}" for k in K]
    return diag, pair


class Ctx:
    """Summary h (B, d) plus token states (B, N, c), token neutral masses (B, N), mask (B, N)."""

    def __init__(self, h, k, v, tmass, tmask, tq=None, ce=None, trel=None, tidf=None):
        self.h, self.k, self.v, self.tmass, self.tmask = h, k, v, tmass, tmask
        self.ce = ce  # (B,) collision energy of the row's (first) spectrum, -1 = unknown
        self.tq = tq  # (B, N) token intensity quantile, -1 for precursor tokens
        self.trel = trel  # (B, N) sqrt(I / I_base), 0 for precursor tokens
        self.tidf = tidf  # (B, N) 1 - share of the group's candidates explaining the peak (set per group)

    @property
    def shape(self):
        return self.h.shape

    @property
    def device(self):
        return self.h.device

    @property
    def dtype(self):
        return self.h.dtype

    def __getitem__(self, i):
        return Ctx(self.h[i], self.k[i], self.v[i], self.tmass[i], self.tmask[i],
                   None if self.tq is None else self.tq[i], None if self.ce is None else self.ce[i],
                   None if self.trel is None else self.trel[i], None if self.tidf is None else self.tidf[i])


def _bin(m: torch.Tensor, k: float) -> tuple[torch.Tensor, torch.Tensor]:
    x = m * (1.0 - k)
    b = x.round()
    return b.long().clamp(0, N_BINS - 1), x - b  # bin, offset from its centre (-0.5..0.5)


class SheetNet2(SheetNet):
    def __init__(self, cfg: SheetNet2Config | None = None):
        cfg = cfg or SheetNet2Config()
        super().__init__(cfg)
        d, c = cfg.d, cfg.cross_dim
        self.int_proj = nn.Linear(5, d)  # + intensity quantile
        self.defect_bias = nn.Embedding(cfg.defect_diff_bins, cfg.heads)
        nn.init.zeros_(self.defect_bias.weight)
        self.count_proj = nn.Linear(cfg.n_counts, d)
        self.to_k, self.to_v = nn.Linear(d, c), nn.Linear(d, c)
        self.q_diag, self.q_pair = nn.Linear(d, c), nn.Linear(3 * d, c)
        self.dist_bias = nn.Embedding(N_DIST, 1)
        nn.init.zeros_(self.dist_bias.weight)
        self.ctx_out = nn.Linear(c, d)
        jh = cfg.judge_hidden
        nc = 2 * len(cfg.comb_k) if getattr(cfg, "comb", False) else 0
        ne = 4 if getattr(cfg, "energy_judge", False) else 0
        ns = 2 if len(getattr(cfg, "step_k", ()) or ()) else 0
        n2 = len(getattr(cfg, "comb2_k", ()) or ()) + len(getattr(cfg, "comb2_losses", ()) or ())
        nc2 = 2 * n2
        rel = bool(getattr(cfg, "comb_rel", False)) and getattr(cfg, "comb", False)
        idf = bool(getattr(cfg, "comb_idf", False)) and getattr(cfg, "comb", False)
        nr_d = (len(cfg.comb_k) + n2) * (int(rel) + int(idf))  # relative heights / idf, diag cells
        nr_p = 2 * len(cfg.comb_k) * (int(rel) + int(idf))  # child + parent, pair cells
        self.judge_diag = nn.Sequential(nn.Linear(4 * d + nc + ne + nc2 + nr_d, jh), nn.GELU(), nn.Linear(jh, jh),
                                        nn.GELU(), nn.Linear(jh, 1))  # fmt: skip
        self.judge_pair = nn.Sequential(nn.Linear(6 * d + 2 * nc + ns + ne + nr_p, jh), nn.GELU(), nn.Linear(jh, jh),
                                        nn.GELU(), nn.Linear(jh, 1))  # fmt: skip
        self.log_temp = nn.Parameter(torch.zeros(()))
        if getattr(cfg, "annot_head", False):  # piece embedding + spectrum summary -> observed?
            self.annot = nn.Sequential(nn.Linear(2 * d, jh), nn.GELU(), nn.Linear(jh, 1))

    # ---- spectrum side ------------------------------------------------------------------
    def encode(self, peaks, mask, adduct, mode, instrument, ce, precursor_mz, tokens: bool = False):
        mz, it = peaks[..., 0], peaks[..., 1]
        mz_all = torch.cat([precursor_mz[:, None], mz], 1)
        it_all = torch.cat([torch.zeros_like(precursor_mz[:, None]), it], 1)
        m_all = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        neutral = mz_all - self.adduct_offset[adduct][:, None]
        bins, off = _bin(neutral, self.cfg.bin_slope)
        defect = ((off + 0.5) * self.cfg.defect_bins).long().clamp(0, self.cfg.defect_bins - 1)
        is_base = (it_all >= it_all.max(1, keepdim=True).values - 1e-6).float() * m_all.float()
        is_prec = torch.zeros_like(it_all)
        is_prec[:, 0] = 1.0
        # intensity quantile within the spectrum (peaks only; 0 = weakest, 1 = base peak)
        itm = torch.where(m_all & (is_prec == 0), it_all, torch.full_like(it_all, -1.0))
        rank = itm.argsort(1).argsort(1).float()
        n_valid = (m_all & (is_prec == 0)).sum(1, keepdim=True).float()
        n_pad = it_all.shape[1] - n_valid
        quant = ((rank - n_pad) / (n_valid - 1).clamp(min=1)).clamp(0, 1) * (is_prec == 0)
        intf = torch.stack([it_all.clamp(min=0).sqrt(), (it_all + 1e-3).log() / 7.0, is_base,
                            is_prec, quant], -1)  # fmt: skip
        x = self.mass_emb(bins) + self.defect_emb(defect) + self.int_proj(intf)
        cond = (self.adduct_emb(adduct) + self.mode_emb(mode) + self.inst_emb(instrument)
                + self.ce_proj(self._ce_features(ce)))  # fmt: skip
        x = x + cond[:, None, :]
        diff = (bins[:, :, None] - bins[:, None, :] + (N_BINS - 1)).clamp(0, N_DIFF - 1)
        dm = mz_all[:, :, None] - mz_all[:, None, :]
        dd = ((dm - dm.round() + 0.5) * self.cfg.defect_diff_bins).long().clamp(
            0, self.cfg.defect_diff_bins - 1)  # fmt: skip
        bias = (self.diff_bias(diff) + self.defect_bias(dd)).permute(0, 3, 1, 2)
        for layer in self.layers:
            x = layer(x, bias, m_all)
        x = self.norm(x)
        if not tokens:
            return x[:, 0]
        tq = torch.where(is_prec > 0, torch.full_like(quant, -1.0), quant)  # -1 marks precursor tokens
        trel = it_all.clamp(min=0).sqrt() * (is_prec == 0)  # intensities arrive base-peak normalised
        return x[:, 0], self.to_k(x), self.to_v(x), neutral, m_all, tq, trel

    def _flat(self, batch):
        b, k = batch["smask"].shape
        flat = {key: batch[key].reshape(b * k, *batch[key].shape[2:])
                for key in ("peaks", "mask", "adduct", "mode", "instrument", "ce", "precursor_mz")}  # fmt: skip
        return b, k, flat

    def summarise(self, batch: dict) -> Ctx:
        """Training batches of one spectrum per example (set_k 1) or several: the tokens of all
        of an example's spectra are concatenated for the cross-attention; h is their mean."""
        b, k, flat = self._flat(batch)
        idx = batch["smask"].reshape(-1).nonzero().squeeze(1)
        h0, kk, vv, tm, msk, tq, tr = self.encode(**{key: v[idx] for key, v in flat.items()}, tokens=True)
        n, c = kk.shape[1], kk.shape[2]
        dev, dt = h0.device, h0.dtype
        H = torch.zeros(b * k, h0.shape[1], device=dev, dtype=dt)
        K = torch.zeros(b * k, n, c, device=dev, dtype=dt)
        V = torch.zeros(b * k, n, c, device=dev, dtype=dt)
        TM = torch.zeros(b * k, n, device=dev, dtype=tm.dtype)
        MK = torch.zeros(b * k, n, device=dev, dtype=torch.bool)
        TQ = torch.zeros(b * k, n, device=dev, dtype=tq.dtype)
        TR = torch.zeros(b * k, n, device=dev, dtype=tr.dtype)
        H[idx], K[idx], V[idx], TM[idx], MK[idx], TQ[idx], TR[idx] = h0, kk, vv, tm, msk, tq, tr
        w = batch["smask"].float().view(b, k, 1)
        h = (H.view(b, k, -1) * w).sum(1) / w.sum(1).clamp(min=1.0)
        return Ctx(h, K.view(b, k * n, c), V.view(b, k * n, c), TM.view(b, k * n),
                   MK.view(b, k * n), TQ.view(b, k * n), batch["ce"].reshape(b, k)[:, 0].float(),
                   TR.view(b, k * n))  # fmt: skip

    def summarise_each(self, batch: dict) -> Ctx:
        b, k, flat = self._flat(batch)
        idx = batch["smask"].reshape(-1).nonzero().squeeze(1)
        h0, kk, vv, tm, msk, tq, tr = self.encode(**{key: v[idx] for key, v in flat.items()}, tokens=True)
        return Ctx(h0, kk, vv, tm, msk, tq, flat["ce"][idx].float(), tr)

    # ---- molecule side ------------------------------------------------------------------
    def piece(self, counts, mass):
        n = self.cfg.n_counts
        if counts.shape[1] < n:  # an H-agnostic store: H counts 0
            counts = torch.cat([counts, counts.new_zeros(counts.shape[0], n - counts.shape[1])], 1)
        bins, _ = _bin(mass, self.cfg.bin_slope)
        return self.count_proj(counts.float() / 10.0) + self.mass_emb(bins) + self.piece_off

    def _cross(self, ctx: Ctx, ex, q, anchor):
        out = []
        cs = self.cfg.cross_chunk
        for s in range(0, len(ex), cs):
            e = ex[s : s + cs]
            K, V, TM, MK = ctx.k[e], ctx.v[e], ctx.tmass[e], ctx.tmask[e]
            att = torch.einsum("cd,cnd->cn", q[s : s + cs], K) / math.sqrt(K.shape[-1])
            dist = (anchor[s : s + cs, None] - TM).abs().round().long().clamp(0, N_DIST - 1)
            att = att + self.dist_bias(dist).squeeze(-1)
            att = att.masked_fill(~MK, float("-inf")).softmax(-1)
            out.append(torch.einsum("cn,cnd->cd", att, V))
        return self.ctx_out(torch.cat(out, 0)) if out else q.new_zeros(0, self.cfg.d)

    def _comb(self, ctx: Ctx, ex, anchor) -> torch.Tensor:
        """(C, 2 * len(comb_k)): per k, the best-matching fragment peak at anchor + k * H within
        tolerance: 0.5 + 0.5 * intensity quantile (0 if none), and 1 - |error| / tol (0 if none)."""
        ks = torch.tensor(self.cfg.comb_k, device=anchor.device, dtype=torch.float32) * M_H
        return self._comb_at(ctx, ex, anchor, ks)

    def _comb2(self, ctx: Ctx, ex, anchor) -> torch.Tensor:
        """(C, 2 * n): the second comb: anchor + k * H for k in comb2_k, anchor - loss for the
        named losses in comb2_losses (same features as _comb)."""
        offs = [k * M_H for k in self.cfg.comb2_k] + [-NEUTRAL_LOSSES[n] for n in self.cfg.comb2_losses]
        ks = torch.tensor(offs, device=anchor.device, dtype=torch.float32)
        return self._comb_at(ctx, ex, anchor, ks)

    def _rel_offsets(self, diag: bool) -> torch.Tensor:
        offs = [k * M_H for k in self.cfg.comb_k]
        if diag:
            offs += [k * M_H for k in self.cfg.comb2_k] + [-NEUTRAL_LOSSES[n] for n in self.cfg.comb2_losses]
        return torch.tensor(offs, dtype=torch.float32)

    def _comb_rel(self, ctx: Ctx, ex, anchor, diag: bool) -> torch.Tensor:
        """(C, n): per offset, sqrt(I / I_base) of the strongest matching peak (0 if none)."""
        return self._comb_at(ctx, ex, anchor, self._rel_offsets(diag).to(anchor.device), feat="rel")

    def _comb_idf(self, ctx: Ctx, ex, anchor, diag: bool) -> torch.Tensor:
        """(C, n): per offset, the idf (1 - share of candidates explaining it) of the most
        discriminative matching peak (0 if none)."""
        return self._comb_at(ctx, ex, anchor, self._rel_offsets(diag).to(anchor.device), feat="idf")

    def _comb_at(self, ctx: Ctx, ex, anchor, ks: torch.Tensor, rel: bool = False, feat: str | None = None) -> torch.Tensor:
        feat = "rel" if rel else feat
        out = []
        cs = self.cfg.cross_chunk
        for s in range(0, len(ex), cs):
            e = ex[s : s + cs]
            tm, mk, tq = ctx.tmass[e].float(), ctx.tmask[e], ctx.tq[e].float()
            a = anchor[s : s + cs].float()
            tgt = a[:, None] + ks[None]  # (c, K)
            tol = (tgt * self.cfg.comb_ppm * 1e-6).clamp(min=0.003)
            err = (tm[:, None, :] - tgt[:, :, None]).abs() / tol[:, :, None]  # (c, K, N)
            ok = (err <= 1.0) & mk[:, None, :] & (tq[:, None, :] >= 0)  # fragment peaks only
            # matched peaks map to 0.5..1 by intensity quantile, so "weak match" != "no peak" (0)
            if feat is not None:
                src = ctx.trel if feat == "rel" else ctx.tidf
                if src is None:  # idf not set (no group context): zeros, same width
                    out.append(torch.zeros(len(e), len(ks), device=err.device, dtype=err.dtype))
                    continue
                tr = src[e].float()
                out.append(torch.where(ok, tr[:, None, :], torch.zeros_like(err)).amax(-1))
                continue
            q = torch.where(ok, 0.5 + 0.5 * tq[:, None, :], torch.zeros_like(err)).amax(-1)
            closeness = torch.where(ok, 1.0 - err, torch.zeros_like(err)).amax(-1)
            out.append(torch.cat([q, closeness], -1))
        return torch.cat(out).to(ctx.h.dtype)

    def _energy(self, ctx: Ctx, ex, logw) -> torch.Tensor:
        """(C, 4): scaled CE (0 if unknown), unknown flag, log w / 10, CE x log w / 10."""
        ce = ctx.ce[ex].float()
        known = (ce >= 0).float()
        x = ce.clamp(min=0) / 50.0
        lw = logw.float().clamp(-30.0, 0.0) / 10.0
        return torch.stack([x, 1.0 - known, lw, x * lw], -1).to(ctx.h.dtype)

    def _step(self, ctx: Ctx, ex, loss) -> torch.Tensor:
        """(C, 2): the best peak pair (a, b) with m_a - m_b = loss + k * H (k in step_k) within
        tolerance: 0.5 + 0.5 * min(quantile a, quantile b) (0 if none), and closeness."""
        ks = torch.tensor(self.cfg.step_k, device=loss.device, dtype=torch.float32) * M_H
        out = []
        cs = max(1, self.cfg.cross_chunk // 8)
        for s in range(0, len(ex), cs):
            e = ex[s : s + cs]
            tm, mk, tq = ctx.tmass[e].float(), ctx.tmask[e], ctx.tq[e].float()
            ok_t = mk & (tq >= 0)
            diff = tm[:, :, None] - tm[:, None, :]  # (c, N, N) m_a - m_b
            pq = torch.minimum(tq[:, :, None], tq[:, None, :])
            okp = ok_t[:, :, None] & ok_t[:, None, :]
            L = loss[s : s + cs].float()
            best_q = torch.zeros(len(e), device=loss.device)
            best_c = torch.zeros(len(e), device=loss.device)
            for kk in ks:
                tgt = (L + kk)[:, None, None]
                tol = (tgt.abs() * self.cfg.comb_ppm * 1e-6).clamp(min=0.005)
                err = (diff - tgt).abs() / tol
                ok = (err <= 1.0) & okp
                best_q = torch.maximum(best_q, torch.where(ok, 0.5 + 0.5 * pq, torch.zeros_like(pq)).amax((1, 2)))
                best_c = torch.maximum(best_c, torch.where(ok, 1.0 - err, torch.zeros_like(err)).amax((1, 2)))
            out.append(torch.stack([best_q, best_c], -1))
        return torch.cat(out).to(ctx.h.dtype)

    def annot_logits(self, ctx: Ctx, ex, e_p) -> torch.Tensor:
        """Fragment-annotation head: will this piece appear as a peak (training only)."""
        return self.annot(torch.cat([ctx.h[ex], e_p], -1)).squeeze(-1)

    def judge(self, ctx, cells: dict) -> torch.Tensor:
        ex = cells["ex"]
        hc = ctx.h[ex]
        if not getattr(self.cfg, "judge_h", True):
            hc = torch.zeros_like(hc)
        out = torch.empty(len(hc), device=hc.device, dtype=hc.dtype)
        d = ~cells["is_pair"]
        if d.any():
            e_p = cells["p"][d]
            cx = self._cross(ctx, ex[d], self.q_diag(e_p), cells["mass_p"][d])
            f = [hc[d], e_p, hc[d] * e_p, cx]
            if getattr(self.cfg, "comb", False):
                f.append(self._comb(ctx, ex[d], cells["mass_p"][d]))
            if getattr(self.cfg, "energy_judge", False):
                f.append(self._energy(ctx, ex[d], cells["logw_p"][d]))
            if len(getattr(self.cfg, "comb2_k", ()) or ()) + len(getattr(self.cfg, "comb2_losses", ()) or ()):
                f.append(self._comb2(ctx, ex[d], cells["mass_p"][d]))
            if getattr(self.cfg, "comb_rel", False) and getattr(self.cfg, "comb", False):
                f.append(self._comb_rel(ctx, ex[d], cells["mass_p"][d], diag=True))
            if getattr(self.cfg, "comb_idf", False) and getattr(self.cfg, "comb", False):
                f.append(self._comb_idf(ctx, ex[d], cells["mass_p"][d], diag=True))
            out[d] = self.judge_diag(torch.cat(f, -1)).squeeze(-1)
        pr = cells["is_pair"]
        if pr.any():
            lo = (
                self.mass_emb(_bin(cells["loss"][pr], self.cfg.bin_slope)[0]) + self.loss_off
            )
            e_p, e_q = cells["p"][pr], cells["q"][pr]
            cx = self._cross(ctx, ex[pr], self.q_pair(torch.cat([e_p, e_q, lo], -1)),
                             cells["mass_q"][pr])  # fmt: skip
            f = [hc[pr], e_p, e_q, lo, hc[pr] * (e_p - e_q), cx]
            if getattr(self.cfg, "comb", False):  # evidence for the child and for the parent
                f += [self._comb(ctx, ex[pr], cells["mass_q"][pr]),
                      self._comb(ctx, ex[pr], cells["mass_p"][pr])]  # fmt: skip
            if len(getattr(self.cfg, "step_k", ()) or ()):
                f.append(self._step(ctx, ex[pr], cells["loss"][pr]))
            if getattr(self.cfg, "energy_judge", False):
                f.append(self._energy(ctx, ex[pr], cells["logw_q"][pr]))
            if getattr(self.cfg, "comb_rel", False) and getattr(self.cfg, "comb", False):
                f += [self._comb_rel(ctx, ex[pr], cells["mass_q"][pr], diag=False),
                      self._comb_rel(ctx, ex[pr], cells["mass_p"][pr], diag=False)]  # fmt: skip
            if getattr(self.cfg, "comb_idf", False) and getattr(self.cfg, "comb", False):
                f += [self._comb_idf(ctx, ex[pr], cells["mass_q"][pr], diag=False),
                      self._comb_idf(ctx, ex[pr], cells["mass_p"][pr], diag=False)]  # fmt: skip
            out[pr] = self.judge_pair(torch.cat(f, -1)).squeeze(-1)
        return out

    def finalize_scores(self, s: torch.Tensor, n_cells: int) -> torch.Tensor:
        """Union-size normalisation and a learned temperature (calibration of the softmax)."""
        return s / max(n_cells, 1) * 100.0 * torch.exp(self.log_temp)
