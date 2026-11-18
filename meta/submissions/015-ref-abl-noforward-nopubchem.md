# 015 · ref-abl-noforward-nopubchem (diagnostic, not our code)

- **Date:** 2026-11-18
- **Status:** scored
- **Git commit:** `2659733` (scripts/ref_ablation.py)
- **Kaggle notebook:** `bindewald/casmi26-ref-noforward-nopubchem`, version 1 (private)
- **Never a final candidate** (public-notebook derivative).

## What changed

- 014 + PubChem channel off (frozen cell 34 subprocess try-block replaced by pass; PC = {})

## Purpose

014 − 015 = the PubChem channel's contribution, the lever our own tier-2 PubChem prior is missing.

## Kaggle result

- **Public LB:** 0.378 (014: 0.388 → PubChem channel worth ≈ +0.01, within noise, once forward models are off)
- **Notebook runtime:** –
- **Submission message:** "REF-ABL B: A + PubChem channel off (diagnostic, not a final candidate)"
