# DDPM source

`ddpm.py` is the fixed-budget local derivative of [vicliv/DTE](https://github.com/vicliv/DTE/tree/2c205204cd9bd21d1ffd3dd180a9f4a94bc6b279), commit `2c205204cd9bd21d1ffd3dd180a9f4a94bc6b279`, `diffusion/ddpm.py`. The upstream MIT license is retained.

This copy preserves the archived benchmark's complete-tail loading, disabled loss-based early stopping, and scalar prediction reshaping. `baselines/ddpm.py` supplies the fixed 100 epochs and merges a final training singleton into the preceding batch for BatchNorm, preserving every row exactly once. Native reverse reconstruction starts from the query and uses 250 steps. The model is the source's actual ResNetDiffusion (128 main width, three blocks, hidden 256); the unused constructor `hidden_size` list is not presented as its architecture.

The migration keeps this local source byte-identical. Source hashes and the synthetic 100-epoch equivalence check are in `notes/` at the repository root.
