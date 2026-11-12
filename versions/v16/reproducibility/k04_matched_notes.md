# Matched main-table backbone ablation

This comparison uses the 24 main-table datasets and seeds 42, 43, and 44. The two methods share the 1024/512 backbone, Adam learning rate 0.002, linear diffusion schedule with beta end 0.02, training splits and order, and the R49 score. The 72 frozen DOCL results were re-audited. The 72 reconstruction-only DDAE models use 100 complete epochs and remove only the auxiliary ranking term. The run checks exact initialization, first-20-epoch parameters, reconstruction RNG, Adam step counts, and scoring RNG for each pair. Each metric is computed separately for the two scoring banks. The two metric values are averaged within each dataset and seed.

The long CSV contains one row per dataset, seed and scoring bank. DDAE and DOCL columns are percentages. Delta columns are DOCL minus DDAE in percentage points. The JSON contains the complete 24-dataset macro results and three-seed sample standard deviations. The seed with the largest paired macro AUC-PR gain is a descriptive example selected on this cohort.

Audit protocol SHA-256 36ff879a13da5c03964c7f273d8d76105b62149ddc8615926e8b6eba2d5a49f1. Closeout SHA-256 d488e184af3455f8adb53cfaad6870ebab74f96f19edf6da82080a0025370c56. Independent recomputation from all archived score vectors reproduces every exported value.
