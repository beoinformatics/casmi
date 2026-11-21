# Plan: fewer phantom ions in the physics scorer

Date: 2026-11-21. Status: step 0 done (flat, upper bound small); steps 1 and 4 dropped; step 3a
collection running; steps 2, 3b, 3c next.
Replaces the first draft (`plan_hshift_depth.md`, depth-aware H-shift prior only).

## Finding

Residual diagnosis (`scripts/physics_residual.py`, 398 gate queries, true structures; the physics
cosine factorises per spectrum as √M · √Q · ρ):

| | np_holdout | nplib_holdout |
|---|---|---|
| M: observed intensity with a predicted ion | 0.88 | 0.73 |
| Q: predicted weight on an observed peak | 0.11 | 0.044 |
| ρ: pattern agreement on matched peaks | 0.72 | 0.73 |
| predicted weight on observed fragments | 0.29 | 0.15 |
| … on unobserved two-cut fragments | 0.40 | 0.54 |
| … on single cuts, neither half observed | 0.25 | 0.28 |
| … on single cuts, other half observed | 0.06 | 0.035 |

- The scorer knows where peaks can appear; it does not know which of its ions appear
  ("phantom ions"). Q falls with size: 0.13 below 20 heavy atoms, 0.02 above 40.
- More enumeration gains nothing: a third cut explains 1 % of observed intensity.
- Charge on the wrong side is a small part (3.5–6 %).
- The H-shift table is counted on single cuts only; two-cut fragments reuse the one-cut row.
  Unambiguous matches differ strongly (positive mode: one cut peaks at k = −1, two cuts at −3).
- Shifts are more alike within a spectrum than chance (entropy 1.32 vs 1.46), mostly per molecule.
- **Not shown yet:** the truth and its three strongest decoys have the same M, Q and ρ. Fewer
  phantoms may raise all candidates alike. The first counted H prior (2026-11-20) was flat for
  that reason. Every step below is judged on within-formula ranking, not on Q.

## Baselines for every gate (within-formula MRR)

| | np | nplib |
|---|---|---|
| physics alone | 0.459 | 0.595 |
| D + physics (023) | 0.573 | 0.668 |
| D + Dphys + physics (024) | 0.610 | 0.683 |

**Ship rule for every step:** non-negative on both splits for the 024 combination and the paired
bootstrap interval excludes zero on at least one. Otherwise record as flat in EXPERIMENTS.md.
Tables are counted on family-honest training spectra only (no holdout structures). Old table
files must keep giving today's scores, so 023 and 024 stay reproducible.

## Step 0 — upper bounds (running; `scripts/hshift_bound.py`, about 1 h CPU)

All 22,220 gate candidates, scored under:

| Variant | Tests |
|---|---|
| `base` | reproduces stored `cos_vAll` (checked: exact) |
| `h_oracle` | H-shift prior per depth taken from the query's true structure; leaks the truth, so an upper bound for any shift prior |
| `h_depth` | one prior per polarity × depth pooled over the gate truths (optimistic stand-in for step 1) |
| `w2_0.3`, `w2_0.1`, `w2_0.0` | two-cut fragments' weight scaled down; the crudest "which ions appear" correction |
| `h_depth_w2_0.3` | both |

Decisions:
- `h_oracle` below +0.02 on both splits → drop steps 1 and 4.
- no `w2` variant moves the ranking → steps 2–3 and 5 need a stronger argument first.
- a `w2` variant passes the ship rule → it is a one-parameter change; tune the factor on
  `np_tune`, not on the gate, then gate once.

## Step 1 — depth-aware counted H-shift prior: DROPPED (2026-11-21, after step 0)

Even the oracle prior gains < +0.01 on nplib_holdout combined with the models, and the pooled
depth prior loses there. See EXPERIMENTS.md 2026-11-21 "Phantom ions step 0".

## Step 2 — fragment-identity coverage check (about 1 h CPU, decides step 3)

Idea (user, 2026-11-21): learn per piece across molecules — "a typical two-cut benzene ring".
The bond table says how easily a bond breaks; nothing records how stable the resulting ion is.

Before building: how much of the gate candidates' predicted weight falls on pieces that training
has seen often enough?

1. Identity of a piece: canonical SMILES of the fragment's atoms (cut positions marked), plus
   depth and polarity.
2. Count identities with `scripts/build_fragment_table.py` (step 3a) on 20,000 training structures.
3. Report, for the gate truths and decoys: share of predicted weight on pieces seen ≥ 20 times
   and with ≥ 5 clean observations or ≥ 20 unobserved (a piece never seen alone is unseen);
   the same for coarser keys (ring system of the piece; formula; heavy-atom count × depth).
4. **Go on if** ≥ 50 % of weight is covered at some key level on nplib_holdout and the covered
   pieces differ between truth and decoys in a meaningful share of queries.

## Step 3 — fragment-identity appearance table (about 1 day, CPU)

**3a. Collection — written:** `casmi/fragtable.py` (`observe`, tested in
`tests/test_fragtable.py`) and `scripts/build_fragment_table.py`. Not yet run at scale.

Counting rules (user, 2026-11-21: a peak family is clean in some spectra and conflated in others):
- A peak is **clean** when exactly one identity of the molecule has an ion (any H shift) within
  tolerance; only clean peaks credit a piece.
- A **shared** peak credits nobody. Each contender is written to `shared/*.parquet` (spectrum,
  m/z, intensity share, identity key, shift, contender weight) for the split-credit pass.
- An **isotope-suspect** peak (a stronger peak one 13C spacing below) is never a positive.
- **Unobserved** (no peak at any of the piece's ions) is always unambiguous.
- Per piece and spectrum one status: clean / shared only / isotope only / unobserved.
- Chance rate: the same ions shifted by +0.05 Da.
- Unit: structures, at most 4 spectra per structure and polarity; no Na/K adducts; validation
  structures excluded in the query.
- Energy (user, 2026-11-21: a deeper piece forms from what is left after the first cut): counts
  are also kept per energy bin (CE unknown, energy per mode < 8, 8–15, 15–27, ≥ 27 meV), and depth
  is part of the key, so rates can be read per depth × energy.

Smoke run (60 structures): one-cut pieces clean 3 %, shared only 7–12 %, unobserved 84–90 %;
two-cut pieces clean 0.3–0.5 %, unobserved 90–96 %; chance 0.7–1.5 %. About 5 s per 60
structures with 2 workers, so 20,000 structures take roughly 15–25 min with 4 workers.

**3b. Split credit:** expectation-maximisation over the shared records: credit ∝ contender
weight × current appearance rate, re-estimate, repeat. Bias check: clean rate vs split-credit
rate for pieces with enough of both; if they disagree systematically, use clean counts only.

**3c. Table and scorer:**
1. `casmi/fragtable.py`: appearance rate with back-off identity → ring system → formula class →
   depth (× energy bin where counts suffice), pseudo-counts as in the bond table, chance rate
   subtracted.
2. `PhysicsScorer`: fragment weight = bond weight × appearance rate (optional path; off by
   default). The piece's own shift distribution replaces step 1's row where counts suffice.
3. Gate; residual diagnosis (Q should rise, and more for the truth than for decoys).
4. Runtime per molecule: about 35 µs per fragment for the identity string; report seconds per
   molecule (budget ≤ 30 s on T4).

## Step 4 — per-molecule shift adaptation: DROPPED (2026-11-21, after step 0)

The oracle headroom (+0.03 to +0.05) is on np_holdout only, with the truth known; a top-5
estimate would recover part of it, below the ship rule.

## Step 5 — bucket-aware learned model (only if steps 0–3 show ranking signal; needs GPU)

The learned version of step 3, which generalises to pieces never seen.

- One token per distinct ion mass of a candidate: physics weight, number of fragments, depths,
  cut types, pooled atom states of the member fragments (D's graph network), energy, polarity,
  adduct.
- Output: a zero-initialised, bounded correction to the bucket's log intensity; score = the same
  cosine. It starts as exactly the physics scorer.
- Loss: ranking of the true structure against same-formula isomers (not spectrum prediction
  alone, which can raise all candidates alike).
- Buckets replace the 128-fragment cap.
- Cost: RunPod has about $1.15 left; needs a top-up and an estimate before starting.

## Order

0 (done) → 3a (running) → 2 → 3b → 3c → 5.

Lesson from step 0: rules that treat every molecule alike (counted shifts, depth priors,
two-cut weights) move truth and decoys together. Only corrections that depend on which pieces a
candidate can form can separate isomers, which is what steps 2, 3 and 5 test.

## Not in scope

Pruning shifts outright (every k keeps ≥ 5 % of unambiguous matches); deeper enumeration; bond
barriers; charge-retention models.
