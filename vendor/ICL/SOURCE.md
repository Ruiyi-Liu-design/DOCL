# ICL source

The tabular implementation follows the archived main-table adaptation of
`baselines/icl.py` in vicliv/DTE commit
`2c205204cd9bd21d1ffd3dd180a9f4a94bc6b279`. The archived adaptation has
SHA-256 `158a2c5a57d7f31d50e2dc0d7a4adf5db7b2083b088f42debc02f444fe45fac5`.
The delivery passes the selected device explicitly, imports pandas only in
the unused F1 helper, and includes the benchmark's final-singleton merge
and exact-view disk offload from the archived execution adapters.
