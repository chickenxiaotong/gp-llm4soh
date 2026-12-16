# Architecture Overview

GP-LLM4SOH estimates battery state of health from a multivariate
historical window. The pipeline consists of five stages:

1. **Graph branch** — per-variable window statistics form graph nodes;
   pairwise correlations with significance filtering and self-loops form
   the adjacency; two graph convolution layers produce structural memory.
2. **Temporal branch** — each variable is sliced along the time axis into
   patches with a fixed length and stride; right-boundary replication is
   applied when needed; patches are projected into the adapter dimension.
3. **Input fusion** — graph embeddings are broadcast to the patch sequence
   and fused through a learnable scaling coefficient.
4. **Backbone and retrieval** — the token sequence is aligned to the
   backbone hidden space, passed through two frozen pretrained decoder
   layers, and aligned back to the adapter space. Each retained layer
   performs structural retrieval through an abstract interface. The
   adapter-space computation inside the injector is shown in `injector.py`;
   the connection between the backbone hidden space and the adapter space
   is shown as abstract alignment operations.
5. **Heads** — a temporal aggregator produces a degradation correction, while
   a residual head captures the local observable health state from the
   latest frame.

The training objective combines a Smooth L1 data term with a boundary
penalty and a pairwise ranking penalty.
