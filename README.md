# GP-LLM4SOH — Illustrative Code and Pseudocode

This repository contains illustrative code and pseudocode for the GP-LLM4SOH
method. It communicates the core computation of the method and is not a
runnable or reproducible implementation.

## Contents

- Variable dependency graph construction and graph convolution
- Temporal patch extraction and input-level structural fusion
- Gated structural retrieval within the frozen decoder backbone
- Temporal aggregation and residual estimation heads
- Composite training objective with domain-knowledge regularizers
- Single-fold training loop, checkpoint, and per-cell aggregation
- Per-target causal preprocessing and sliding-window construction

## Layout

- `configs/default.yaml` — default hyperparameters
- `src/gp_llm4soh/` — core modules
- `scripts/train_single_fold.py` — single-fold, single-seed training entry
- `scripts/prepare_windows.py` — preprocessing entry
- `docs/architecture.md` — architectural overview
- `docs/tensor_shapes.md` — tensor shape table
