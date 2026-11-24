# DIF source

`dif.py` and `net_torch.py` are the local frozen Deep Isolation Forest files from the [vicliv/DTE baseline snapshot](https://github.com/vicliv/DTE/tree/2c205204cd9bd21d1ffd3dd180a9f4a94bc6b279/baselines/deep_iforest). Its MIT license is retained. The network code retains the upstream comments and attribution.

The benchmark's existing compatibility changes remain: integer Python seeds, platform-safe integer indices, and independent encoding of query inputs even when their row count equals the training row count. The package migration changes only `from baselines.deep_iforest import net_torch` to a relative import. No new algorithm or scoring change is introduced here.

The adapter uses 50 random representation ensembles, six isolation trees each, 256 maximum subsamples, and the native CERE/DEAS behavior. There are no gradient-training epochs. The serialized detector includes both neural representations and fitted forests. Source hashes and query/serialization checks are recorded in `notes/`.
