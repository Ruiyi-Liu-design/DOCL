# PyOD 1.1.3

The adapters in `baselines/vae.py` and `baselines/deepsvdd.py` use the original PyOD classes from the distribution pinned in this directory's `requirements.txt`. The package is installed into its own Python 3.12 environment so TensorFlow can use the same NumPy version as the paper runs. The CPU worker runs without importing TensorFlow into the benchmark process.

The archived reference adapters and installed PyOD model file SHA-256 digests are recorded below. This package contains the two current TensorFlow comparators; the removed kNN adapter is not part of the current main table.

| File | SHA-256 |
| --- | --- |
| `engine/cpu_remaining.py` | `41d5e52e7be6d5022ec3b2bbeb9a3ad72fd4a03b5ddb06faee30a6bc8f9ab5fd` |
| `baseline_worker.py` | `488e37895b637401714bb8b5afa2215af14a59ad7dd4d2cedfbb86bad38edec6` |
| `pyod/models/vae.py` | `011c0baa331844460722da957e887a7a993a3a04249ae3d20a2733bfecf73fa7` |
| `pyod/models/deep_svdd.py` | `b23ced852ded6a6d8aec1d3c7d0d9b0950d123d4deff54f0dc3e95f11d8922e9` |

The worker uses legacy Keras and preserves the archived integer seed bounds under Python 3.12 with a process-local compatibility shim. The worker does not patch the installed package. VAE draws both banks, while DeepSVDD uses one deterministic score vector. Checkpoints contain VAE weights, or DeepSVDD weights and its fitted center. Failed worker logs remain in the method attempt directory.

The PyOD project and license are available at [yzhao062/pyod](https://github.com/yzhao062/pyod). The release license is included in this directory.
