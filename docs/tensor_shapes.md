# Tensor Shapes

| Stage | Input | Output |
|---|---|---|
| Window | X [B, L, N] | — |
| Node features | X [B, L, N] | V [B, N, 4] |
| Adjacency | X [B, L, N] | A_hat [B, N, N] |
| GCN | V, A_hat | E_graph [B, N, d_model] |
| Temporal patches | X [B, L, N] | patches [B, N, K, P] |
| Patch embedding | patches | E_patch [B, N, K, d_model] |
| Fusion | E_graph, E_patch | E_fused [B, N, K, d_model] |
| Token reshape | E_fused [B, N, K, d_model] | tokens [B, N*K, d_model] |
| Input alignment | tokens [B, N*K, d_model] | H_backbone [B, N*K, 768] |
| Structural injection | H_backbone [B, N*K, 768], E_graph | H_backbone [B, N*K, 768] |
| Output alignment | H_backbone [B, N*K, 768] | H_adapter [B, N*K, d_model] |
| Temporal aggregator | H_adapter | y_soh [B] |
| Residual head | X[:, -1, :] | dy [B] |
| Output | y_soh, dy | y_hat [B] |
