# Decision log

Newest entries go at the top. Each one records the evidence, the decision and what would change
it. Detailed numbers live in `EXPERIMENTS.md` and `meta/submissions/`.

---

## 2026-11-14 · After submissions 001 (0.175) and 002 (0.181): add spectral evidence for DB candidates

**Evidence**
- **001**: the baseline with library cosine and a popularity prior over 2.8M structures scored
  **0.175**. Our np_holdout validation predicted about 0.42 to 0.53.
- **002**: identical except for a 90M full-PubChem DB, which raised nplib external coverage from
  53% to 80%. It scored **0.181**, a gain within public-LB noise (about 125 molecules, so one rank
  step on one molecule is about 0.004).
  - **Conclusion:** coverage alone doesn't help while DB candidates are ranked only by
    popularity (in_coconut, then literature count). With 1,500 to 10,000 candidates per mass
    window, an undocumented true compound almost never reaches the top 25.
- **The local `test.parquet` is a copy of `enveda-180` train spectra**, so local runs say nothing
  about accuracy.
- **Our validation is optimistic.** The np splits are famous, heavily measured compounds, so the
  library and literature priors look far better than they are on the hidden test. Public
  notebooks show the same gap (panel about 0.97, LB 0.488). Decisions should weight nplib more.
- **Public notebooks (`meta/public_notebooks_review.md`):**
  - haideptry's standalone pipeline reaches **0.30 to 0.34** with a pool of only 711k (COCONUT ∪
    train). Its edge is spectral evidence for ranking candidates:
    - analog propagation (modified cosine ±200 Da, analog structures vote via sim⁴ × Tanimoto);
    - a learned spectrum→fingerprint model (FPNet);
    - a MetFrag-lite fragment score;
    - all fused by a HistGBDT over about 31 features.
  - The 0.465 base adds a 106M-PubChem documentation prior, ICEBERG/GLACIER and RRF fusion.
  - The 0.47 to 0.49 notebooks are mostly LB-noise overlays on top of that base.

**Decision (user-approved)**
1. **Next: analog propagation.** It uses our own 2.54M-spectrum index and RDKit, with no new
   data. It should help c2 (structural neighbours vote for candidates) and give a foothold on c3.
2. **In parallel: the Phase 4 learned ranker** (contrastive spectrum ↔ fingerprint). The first
   real training run goes on RunPod, budget **about $1 to 3** (1 GPU, 1 to 3 h).
3. **Then a Phase 5 fusion model** (GBDT) over library cosine, analog score, model score,
   prior, ppm error and fragment score. The model reorders ranks 2 to 25 freely, but moves rank 1
   only on strong evidence. That's the lesson from the public notebooks.
4. **Keep the 90M full-PubChem DB.** It costs little (3 ms lookup, 0.48 s/molecule on Kaggle)
   and becomes useful once candidates are ranked by evidence.

**Deferred or needs approval later:** PubChem SID counts (documentation prior), external
spectral libraries built from original sources (GNPS/MassBank/MoNA), LOTUS/PubChemLite,
ICEBERG weights, a de novo generator.

**What would change this:** if analog propagation plus the learned ranker don't move the LB
above about 0.25, re-examine the hidden-test class mix. Class 3 or class 1 molecules with
external-only spectra may dominate, which would shift priority to external libraries and de novo
generation.
