# Calibrating validation to the leaderboard (plan, 2026-11-20)

User idea: reweight the validation molecules so that, for every submitted version, the weighted
validation score reproduces its public LB score. The fitted weights show which kinds of molecules
the hidden test emphasises, and give a validation judge that tracks the LB.

## Data

- Versions 008+ share class-1 library matching (train + MassBank + GNPS); probe A (008, hits
  only) = 0.091 is that class-1 contribution. For these versions
  LB_v − 0.091 ≈ Σ_i w_i rr_{v,i}, with rr_{v,i} the c2 reciprocal rank of validation molecule i
  under version v (answer in the DB, no reference spectra), Σ w_i ≤ 1 (the rest: class 3, ≈ 0).
- LB points: 008 0.247, 009 0.237, 010 0.247, 011 0.238, 013 (= 011) 0.238, 016b 0.259,
  018 0.282, 019 0.288, 020 / 021 (pending).
- rr_{v,i}: build/rerun_versions.sh reruns each version's exact pipeline cfg on the parity set
  (artifacts/parity: 425 molecules = np_holdout 125 + nplib_holdout 300, c2 masking via
  holdout_ik14) -> build/rerun/<v>.csv; resumable, started 2026-11-20 evening.

## Model

Exponential tilting (maximum-entropy weights): w_i ∝ exp(β · x_i), minimise
Σ_v ((LB_v − 0.091 − Σ_i w_i rr_{v,i}) / σ)² + λ ‖β‖², σ = 0.035 (LB SE), plus a free total
mass for class 2. Features x_i (user, 2026-11-20): log(1 + n) of aromatic rings, H-bond donors,
H-bond acceptors, heavy atoms; plus split (np / nplib), CHO vs N. Not XGBoost: there are only
~10 aggregate targets, no per-molecule labels.

Check: leave-one-version-out prediction of each LB score vs the unweighted validation score;
only if it predicts better is the weighting used as a judge.

## Questions the fit should answer

Per feature: the coefficient β (> 0: such molecules weigh more in the hidden test than in
validation) and the implied hidden-test mean Σ w_i x_i vs the validation mean, with bootstrap
intervals over the LB noise. Examples: is there an overrepresentation of CHO-only molecules
(hint: 016b → 018/019 gained +0.08–0.10 within formula on validation, mostly on N-containing
molecules, but only +0.03 on the LB)? Are hidden-test molecules heavier, more aromatic, with
more H-bond donors / acceptors? np-like (timsTOF) or nplib-like? Larger candidate windows?

## Limits

- Identifiability: a feature is only measurable where our versions perform differently along
  it; if every version does equally well on heavy and light molecules, the LB says nothing about
  the test's masses. The fit should report such features as undetermined.
- ~10 LB points, each ± 0.035: a handful of parameters at most, with regularisation towards
  uniform weights. Per-molecule weights or flexible models (XGBoost) would fit LB noise.
- Overfitting the public LB (31 % of the test, ~124 molecules): coarse, distribution-level
  weights carry over to the private 69 % if public / private are a random split; a per-molecule
  fit would not.

## Rules

Uses only the public scores of honest submissions, one weighted average per version; no labels
or individual answers are extracted from the LB, and nothing about specific test molecules
can be memorised with a few distribution-level parameters.
