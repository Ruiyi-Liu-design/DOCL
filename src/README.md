# DOCL and matched reconstruction source

Run the main-table DOCL configuration (K04) or its reconstruction-only DDAE control on one canonical dataset. The input is an NPZ archive with a finite two-dimensional array named X and binary row labels named y (0 normal, 1 anomaly). Keep the source feature dtype and row order. The [dataset manifest](../docs/datasets.csv) identifies the 24 canonical datasets. Raw data and trained weights are outside this source package.

## Environment

The audited run used Python 3.12.10 on Windows, PyTorch 2.5.1+cu124, CUDA 12.4 and the package versions in requirements.txt. From this `src` directory in a Python 3.12 environment:

    python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install -r requirements.txt

These commands use the CUDA 12.4 wheel. A compatible NVIDIA driver is needed for the audited CUDA setting. Hardware and library changes can affect exact floating-point results.

## Run a paired case

    python run_one.py /path/to/canonical_dataset.npz results/docl42 --method DOCL --seed 42 --device cuda
    python run_one.py /path/to/canonical_dataset.npz results/ddae42 --method DDAE --seed 42 --device cuda

Each command creates a new output directory, trains one model for 100 total epochs and writes model.pt, scores.npz and result.json. The score archive includes both R49 banks and the original row indices. The DOCL run uses a 20-epoch reconstruction-only warm-up followed by the ranking weight 0.1 and margin scale 0.25. The paired DDAE uses the identical backbone, optimizer, schedule and evaluation-noise replay with the ranking weight set to zero. Both use learning rate 0.002, widths 1024/512, beta end 0.02 and R49 with offsets 2,000,000 and 12,000,000 from the run seed. Use the same input and seed for both arms. Repeat with seeds 43 and 44. Compute each metric separately for A and B. Average the metric values within each seed and average seeds within each dataset before calculating the equal-weight dataset macro mean.

The supplied full feature matrix is passed directly to StandardScaler before splitting. The loader supplies the transformed features as contiguous float32 matrices. For each seed, the legacy NumPy random state shuffles the normal row IDs. The first floor-half of the normal rows trains the model. The remaining normal rows and then all anomalies in original order form the test set. Batch size is the nearest power of two between 8 and 8192 to floor(total rows/10), with ties toward the smaller power.

## Validation and source

The normalized float32 input matrices, ordered train/test indices and test labels from this wrapper exactly matched the archived K04 arrays and split files for all 24 selected datasets and seeds 42, 43 and 44. The file input_audit.csv records all 72 checks and the corresponding canonical dataset, normalized array and split SHA-256 values. The wrapped trainer and model modules match the source hashes registered in the main study. A CPU smoke test checks execution on synthetic data. The reported metrics in the manuscript use CUDA.

The files core.py and experiments/docl.py are frozen snapshots used in the study. The vendored AnoDDAE model and utilities are derived from [AnoDDAE](https://github.com/sattarov/AnoDDAE) at commit bc1c5cc827cd8f6a6aa1ef5e75441bfd5b858ec0, with the study's frozen local implementation. The included AnoDDAE LICENSE is the upstream MIT license. Frozen source hashes are recorded in [source_integrity.json](../docs/source_integrity.json).
