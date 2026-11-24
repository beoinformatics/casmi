# From a failed ranking loss to a top-peak objective (23–24 Nov 2026)

How one negative result turned into a new training objective. Each step is a question, the
test that answered it, and what followed. Numbers and scripts are in `EXPERIMENTS.md` (entries
of 23 Nov evening and 24 Nov). Decisions are in `meta/decisions.md`.

All MRR values are within-formula (the true structure against its same-formula isomers from the
candidate DB), on the validation gate (np_holdout + nplib_holdout), on a 0–1 scale where higher is
better, unless a table says otherwise.

---

## 1. Can we train the model to rank isomers directly? (v7: no)

v7 fine-tuned Learned Physics (w256) with an extra loss: on each training spectrum, the true
structure should score above 4 same-formula decoys.

| | w256 | v7 |
|---|---|---|
| training queries, MRR vs 4 decoys | 0.630 | 0.812 |
| held-out spectrum cross-entropy (lower is better) | 2.707 | 3.034 |
| gate, Learned Physics alone (296 queries) | 0.627 | 0.579 (−0.048) |
| gate, decoys mostly COCONUT-only (133) | | −0.071 |

The ranking loss found a shortcut. The training truths are library molecules and most decoys are
COCONUT-only, so "looks like library chemistry" separates them. The model also gave up spectrum
fidelity. **Principle (user):** optimise spectrum fidelity and use MRR as the check, not as the
loss. A constrained version ("walk the ridge") stays allowed.

## 2. Does spectrum fidelity predict MRR?

Across 11 Learned Physics checkpoints (136 shared queries), the true structure's log-likelihood
of its spectrum correlates with gate MRR (Spearman 0.73). It predicts well at the bad end
(−6.0 → 0.45; v7 −5.48 → 0.57), but among the good models MRR is flat (0.61–0.62 between −5.40
and −5.27). Fidelity is necessary but not sufficient: a model can raise the truth's likelihood
with broader predictions that raise the isomers' likelihood too.

## 3. Where in the spectrum is the ranking decided?

Truth − best isomer log-likelihood gap, split by peak size (326 queries; per spectrum, then per
query; higher favours the truth):

| peak size | peaks per spectrum | share of intensity | gap |
|---|---|---|---|
| > 10 % | 1.8 | 0.46 | **+0.108** |
| 1–10 % | 14 | 0.39 | +0.008 |
| 0.1–1 % | 37 | 0.15 | +0.002 |
| < 0.1 % | 10 | 0.006 | 0.000 |

The 1–2 largest peaks carry the gap. Noise peaks already count for nothing. 45 % of the
measured intensity gets almost no predicted share from the true structure: missing fragments,
not wrong sharing.

## 4. Could depth-3 fragments fill the gap? (no, in any form)

As explicit fragments, depth 3 explains more for truth and isomers alike (re-ranking: ±0.005).
The user's alternative was depth 3 as an ensemble statement: a normalised density of the m/z values
depth-3 fragments can reach, so that a large peak outside every reachable region counts against
the candidate. It is null at three floors (best +0.001). The reason:

| large peaks without a depth-2 fragment (share of intensity) | truth | best isomer |
|---|---|---|
| inside the depth-3 regions | 0.071 | 0.084 |
| unexplained even at depth 3 | 0.071 | 0.075 |

The unexplained peaks are shared by all isomers, so they cancel. Across formulas they would not,
but formula errors are small: in the full pipeline, a perfect formula decision is worth at most
+0.04 MRR@30, perfect isomer ranking +0.29.

## 5. The reduced problem: formula given, top 3 peaks only

User framing: find the isomer that reproduces the 3 largest peaks, their positions and relative
sizes. With the same model:

| peaks used | positions | relative sizes only |
|---|---|---|
| top 1 | 0.517 | 0.292 (= random) |
| top 3 | 0.576 | 0.346 |
| all | 0.619 | 0.500 |

The top 3 carry 93 % of the model's performance, almost all of it through positions.

## 6. What is the ceiling? (measured spectra as perfect predictions)

Each candidate's own measured library spectra stand in for a perfect prediction. 140 queries
where the truth and an isomer have spectra (median 6 candidates; random 0.418). Each candidate
gets its best match among the same number R of random references, so candidates with many
spectra get no extra tries. (Picking the reference with the closest collision energy failed:
energies are not comparable across libraries.)

| prediction | top 3 | all peaks |
|---|---|---|
| measured, R = 1 | 0.835 | 0.817 |
| measured, R = 10 | **0.927** | 0.900 |
| sizes off by a typical factor of 2.7 | 0.899 | 0.891 |
| sizes shuffled | 0.835 | 0.838 |
| positions only | 0.793 | 0.852 |
| Learned Physics (w256) | | **0.755** |

Three peaks suffice, and size errors up to a factor of ~3 are cheap. The model is below even
"positions right, sizes shuffled", so its main error is positions: true fragments get almost no
intensity.

## 7. The new objective

A training term that rewards fidelity where the ranking is decided, with a tolerance where it is
not. For each training spectrum's 3 largest rows (clean pieces only):

    q · softplus(β (log(q/3) − log p)) / β

- **Smooth:** differentiable everywhere. The discrete parts (which peaks, which fragment) come
  from the data.
- **No decoys,** so there is no shortcut to learn.
- **Tolerant:** no cost within a factor of 3.
- **Budget-bound:** spreading intensity everywhere falls below the threshold.

Held-out cross-entropy is constrained to +0.02. First epoch: top-3 hit rate 0.657 → 0.713, and
cross-entropy improved too (2.788 → 2.740).

## 8. The peak-fragment model (Dcut) needs a different fix

Dcut reads the spectrum and assigns peaks to fragments. Its matched top peaks go only 0.5 % to
"unexplained", so the top-peak term would teach it nothing. Its gap is the fragment set: it sees
only depth-1 fragments, which explain 55 % of the top-peak intensity. Depth 2 with 512 slots,
ranked by physics weight, keeps 95 % (128 slots in enumeration order today: 52 %). A shortcut
check (gain the same for both decoy types) found no v7-like bias in Dcut.

## 9. Running (24 Nov)

A 2 × 2 on parallel pods: {Learned Physics with the top-peak term, Dcut with depth 2} × {with, without
cut-atom attention}. Attention is zero-initialised, so each variant's control is the run without it.
Judged on the within-formula gate against w256 / Dcut, on both splits and by decoy type.
