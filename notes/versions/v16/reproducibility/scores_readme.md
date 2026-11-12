# Metric tables and aggregation

The CSV files contain computed metrics for the configurations and data scopes used in the manuscript. Scores are percentages. Differences and standard deviations are in percentage points (pp). Each `dataset_id` is a frozen experiment identifier and can be joined to `datasets.csv`.

## Main comparison

| File | Data rows | Row definition |
|---|---:|---|
| `scores_main_seed_bank.csv` | 2,808 | One of 52 datasets × 9 methods × 3 training seeds × 2 scoring banks. The `selected24` flag identifies the main-table subset. |
| `scores_main_dataset.csv` | 468 | One dataset and method, with the three-seed mean, sample SD over seed means, and mean absolute A/B scoring gap. The unrounded archive means are retained for ranking. |
| `scores_main_summary.csv` | 18 | One scope (`selected24` or `full52`) and method. Includes macro means, mean ranks, strict wins, and the two seed variability summaries. |

`DOCL_K04` is the DOCL configuration reported in the main table. The main 24 datasets were chosen from the 52-dataset development pool using observed results for that configuration. Both scopes are descriptive development comparisons. Method scores on the full 52 datasets are included in the same files.

For each dataset, method, and training seed, we average the two bank metrics. The dataset mean and sample SD then use those three seed means. The dataset's `mean_abs_ab_gap_pp` is the mean of the three absolute A/B differences. The macro mean weights datasets equally. Ranks are computed within each dataset from unrounded means, with rank 1 for the largest value and midranks for ties. A strict win requires a value greater than every other method's value. `average_dataset_seed_sd_pp` averages the dataset-level seed SDs, whereas `macro_seed_sd_pp` is the sample SD across the three dataset-macro seed means.

## Earlier 24-dataset experiments

| File | Data rows | Row definition |
|---|---:|---|
| `scores_ablation_seed_bank.csv` | 1,008 | One dataset, ablation arm, training seed, and scoring bank. The archived arm key is retained. |
| `scores_ablation_summary.csv` | 28 | One ablation arm and seed scope, after averaging A/B metric values. For `seed=all`, the sample SD is computed across the three macro seed means. |
| `scores_ablation_matched.csv` | 4 | Matched DDAE and uniform DOCL, with one row for each seed and one three-seed macro row. Includes absolute metrics and paired DOCL−DDAE differences. |
| `scores_mixed_seed_bank.csv` | 432 | One dataset, mixed-training method, training seed, and scoring bank. |
| `scores_mixed_summary.csv` | 12 | One mixed-training method and seed scope, after averaging A/B metric values, with macro seed SD in each `seed=all` row. |

The matched ablation uses archived arms `DDAE_native` and `uniform`. Archived ablation arm `DDAE` is the separate recipe. The mixed-training DDAE also uses a separately specified recipe. The earlier ablation and mixed-training cohort contains 24 datasets, five of which share exact IDs with the main-table subset. In the mixed-training experiment, models fit and score the same unlabeled feature rows.

Run `python scores_verify.py` from this directory to regenerate the tabulated aggregations in memory and check them against the exports. This procedure starts from the exported per-bank metric values.

## Audit bindings

During export, the protocol digest and all report-file digests were verified against each audit closeout. The main analysis was also bound to the selected dataset list recorded in `user_restored_previous24_20261112.json` (SHA-256 `6dd2a78cd2859cab0fa51030a12cd2d326d51b939e62e665b8e60e73fc1afa81`). Dataset, method, seed, and bank keys were checked for duplicates and missing combinations. Exported per-dataset means were recomputed from the archived per-bank metric values.

| Scope | Protocol SHA-256 | Audit closeout SHA-256 |
|---|---|---|
| Main K04 and eight comparators | `0fa559a223d17702e184e1ff636d20512407d0c37ab20562d2ccaae128abb58b` | `6a49879fb72e53a5049bf0fa9ef9893ba716f295e0eedb507456047d2d207538` |
| Earlier ablation | `1d5065647a6e9dc97237899be5e0500e3f22ebcd6774e8348920bf46d6c3d282` | `87bc91a15b88103548da87f81b5a9edd5795c6acb64aee91f6acf1432308a7af` |
| Earlier transductive mixed training | `4e60e0f41977a3f9179d90f879fa5855170496bd4d8249df4236180b64cc984b` | `486bb094b91459f5cff469926beca5b2b10872a953232dbdc4b8d354d42aa062` |
