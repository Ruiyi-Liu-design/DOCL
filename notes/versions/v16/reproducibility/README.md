# DOCL v14 supplementary material

The manuscript reports a development comparison on 52 datasets, the selected 24-dataset main comparison, a matched K04 backbone ablation on the main-table datasets, and earlier auxiliary studies. The dataset manifest identifies each scope. Scores are percentages and method differences are percentage points.

- datasets.csv and dataset_notes.md document source versions, input identities and available label rules.
- methods.md gives the method settings, local adaptations and implementation sources.
- scores_readme.md describes the main, earlier ablation and mixed-training CSV files.
- k04_matched_notes.md describes the additional matched K04 CSV and JSON files.
- Run python scores_verify.py to verify the score aggregations in this supplement.
- k04_source contains the frozen trainer and a one-dataset entry point for both arms of the matched comparison.

Dataset providers retain control of access to their original files. The manifest marks label mappings and transformations that could not be recovered from the archived source records. This archive contains aggregate and dataset-level metric tables. It does not redistribute original datasets or model weights.
