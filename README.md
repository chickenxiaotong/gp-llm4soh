# GP-LLM4SOH — Illustrative Code and Pseudocode

This repository provides illustrative code and pseudocode for
GP-LLM4SOH, together with a cell-wise five-fold split list.

The materials describe the core computations and model workflow.
Dataset-specific loading, pretrained backbone integration, and some
adapter–backbone interfaces are represented by abstract operations.
The repository is intended to accompany the methodological description
in the paper rather than serve as a complete executable reproduction.

## Contents

- Variable dependency graph construction and graph convolution
- Temporal patch extraction and input-level structural fusion
- Gated structural retrieval at the first two frozen decoder layers
- Temporal aggregation and last-frame residual estimation
- Composite training objective with domain-knowledge regularizers
- Illustrative single-fold, single-seed training and validation workflow
- Per-target causal preprocessing and sliding-window construction
- Per-cell RMSE calculation and aggregation across seeds
- Cell-wise five-fold assignments and split seed fields

## Layout

- `configs/default.yaml` — reference configuration values
- `src/gp_llm4soh/` — illustrative model and processing modules
- `scripts/train_single_fold.py` — illustrative single-fold,
  single-seed training workflow
- `scripts/prepare_windows.py` — illustrative preprocessing workflow
- `docs/architecture.md` — architectural overview
- `docs/tensor_shapes.md` — tensor dimensions and interfaces
- `fold_assignments.csv` — training, validation, and test assignments
  for the four battery subsets

## Fold Assignments

`fold_assignments.csv` contains the following fields, which were used for ablation study:

| Field | Description |
|---|---|
| `dataset` | Battery subset |
| `cell_id` | Cell identifier |
| `fold` | Outer fold index, from 1 to 5 |
| `role` | `train`, `validation`, or `test` |
| `split_seed_base` | Base seed recorded for split generation |
| `outer_split_seed` | Seed recorded for the outer split |
| `inner_split_seed` | Seed recorded for the training–validation split |

Here, `train` denotes optimization-training cells, `validation`
denotes cells used for model selection, and `test` denotes outer
held-out cells.

The file covers 438 subset–cell records and 400 distinct cell
identifiers:

| Subset | Cell records | Test cells in folds 1–5 |
|---|---:|---|
| Stanford | 41 | 9, 8, 8, 8, 8 |
| Stanford_2 | 181 | 37, 36, 36, 36, 36 |
| SDU | 86 | 18, 17, 17, 17, 17 |
| Tongji | 130 | 26, 26, 26, 26, 26 |

Each subset–cell record appears once in each fold and is assigned
to the test set exactly once across the five folds. Training,
validation, and test assignments are mutually exclusive within
each subset and fold.

Stanford and Stanford_2 share 38 cell identifiers and use separate
subset-specific partitions. Evaluations of a shared cell therefore
belong to different training and validation contexts.

The CSV provides explicit assignments. Regenerating them from the
seed fields also requires the original cell ordering, splitting
algorithm, and rounding convention.

## Implementation Scope

The graph-construction and injector modules illustrate the core
operations described in the paper. Abstract operations identify
interfaces or external components whose implementation is not
expanded in this repository.

Internal widths and parameter-sharing choices marked as illustrative
are examples rather than specifications of the original experimental
implementation. Parameter counts, FLOPs, latency, and reported
prediction results cannot be verified from this illustrative package
alone.

## Data Source

The datasets are obtained from the BatteryLife benchmark:

https://github.com/Ruifeng-Tan/BatteryLife

The evaluated subsets are Stanford, Stanford_2, SDU, and Tongji.
