# 014 · ref-abl-noforward (diagnostic, not our code)

- **Date:** 2026-11-18
- **Status:** scored
- **Git commit:** `2659733` (scripts/ref_ablation.py)
- **Kaggle notebook:** `bindewald/casmi26-ref-noforward`, version 1 (private)
- **Never a final candidate** (public-notebook derivative).

## What changed

- 012 with ICEBERG / GLACIER / N1 scoring budgets set to 1 s (frozen cell 41, 3 lines)

## Purpose

Measures the forward models' contribution and makes the fast (~3–4 h) baseline for later ablations.

## Kaggle result

- **Public LB:** 0.388 (012: 0.485 → forward models worth ≈ +0.10 on the public LB)
- **Notebook runtime:** –
- **Submission message:** "REF-ABL A: 012 with ICEBERG/GLACIER/N1 budgets 1 s (diagnostic, not a final candidate)"
