# Phase 4: Learned ranker (draft, 2026-11-14)

Status: **draft**. Revise after `meta/public_notebooks_review.md` lands and the first LB score
is in (the Phase 3 exit). Scope source: AGENTS.md §4, Phase 4.

## Goal

Replace the popularity prior for DB candidates with spectral evidence: score
**(query spectra, candidate structure)** pairs with one model. Library hits and DB candidates
then get comparable scores.

**Exit:** a clear gain over Phase 3 on np_holdout c2 (0.719) and nplib c2 (0.195), without
hurting c1, and inference within budget on T4/P100 (fp16/fp32, ≤ 30 s/molecule).

## Model v1: contrastive spectrum ↔ fingerprint (CLIP-style)

- **Molecule encoder:** a Morgan fingerprint (r=2, 2048 bits; maybe + MACCS) fed to an MLP
  that outputs a d=256 embedding. It's cheap, so all ~2.8M DB structures can be embedded once
  offline and stored as fp16 (~1.4 GB).
- **Spectrum encoder:** a small transformer over peaks (top-N ≤ 64–128, from
  `PreprocessConfig`).
  - **Peak token:** m/z with Fourier features, sqrt intensity, and the neutral loss to the
    precursor.
  - **Global tokens:** adduct, ion mode, collision energy, precursor mass, instrument family.
  - **Output:** the d=256 embedding.
- **Set aggregation:** one molecule has 1–9 spectra. v1 uses the mean of per-spectrum cosine
  scores; v2 adds attention over the spectrum set.
- **Loss:** InfoNCE over a batch of structures. **Hard negatives** are DB isomers with the same
  formula or within ±10 ppm, which is exactly the c2 ranking problem. There's an optional
  auxiliary loss predicting fingerprint bits from the spectrum (MIST-style).
- **Training data:** train-split rows only (no validation IK14s), excluding junk, test adducts
  first. Sample by structure and upweight timsTOF data, but `enveda-180` is drug-like, so
  balance it against the NP-like libraries.

## Ranking at inference

For each molecule, take the DB window at ±10 ppm (median about 200 candidates) plus library
hits, score them all with the model, and blend with:
- the library cosine score (strong for c1);
- the prior (in_coconut, n_pmid).

The blend is a simple weighted sum in v1, with weights tuned on np_tune. Phase 5 replaces it
with a GBDT.

## Code layout

| file | content |
|---|---|
| `casmi/models/featurize.py` | spectrum → token tensor; SMILES → fingerprint (RDKit) |
| `casmi/models/encoders.py` | `SpectrumEncoder`, `MolEncoder` (PyTorch) |
| `casmi/models/data.py` | training sampler: structure-balanced, hard negatives from the DB |
| `scripts/train_contrastive.py` | training loop, AMP fp16, checkpoint + config + preprocessing hash |
| `scripts/embed_db.py` | embed all DB structures → `artifacts/db/emb_*.npy` |
| `casmi/candidates/learned.py` | `LearnedRanker` (same interface as `BaselineRanker`) |
| `scripts/evaluate.py` | new `learned` predictor |

## Compute

- **Local CPU:** featurisation, unit tests and tiny smoke runs only.
- **Training:** a single 24 GB RunPod GPU (RTX 4090 / A5000, about $0.3–0.7/h), roughly 1–3 h
  per run. Budget about $20–40 in total for Phase 4.
- **Inference on Kaggle:** a T4 or a CPU fallback. The 2.8M DB embeddings are precomputed, so
  scoring is one matrix product per molecule.

## Decisions needed from the user

1. **DreaMS weights**, an external pretrained spectrum model, for initialisation. AGENTS.md
   suggests trying them, but it's an external model, so it needs approval plus a licence check
   (winning code must be MIT).
2. **RunPod setup:** which GPU and image. The container needs to sync code and artifacts
   (the library at 0.9 GB, the DB at 90 MB, train-split peaks).
3. **PyTorch** as a dependency. It's in the Kaggle image; locally we'd install a CPU build.
