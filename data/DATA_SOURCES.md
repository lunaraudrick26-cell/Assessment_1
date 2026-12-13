# Data sources

Every file in this folder is the official original, byte for byte. `CHECKSUMS.sha256` lists
their SHA-256 values and `python src/verify_data.py` checks them.

| File | Dataset | Official source | SHA-256 (first 16) |
|---|---|---|---|
| `car.data` | Car Evaluation, 1,728 × 7 | UCI ML Repository, `car+evaluation.zip` — Bohanec (1988), doi:10.24432/C5JP48 | `b703a9ac69f11e64` |
| `adult.data`, `adult.test`, `adult.names` | Adult / Census Income, 32,561 + 16,281 rows | UCI ML Repository, `adult.zip` — Becker & Kohavi (1996), doi:10.24432/C5XW20 | `5b00264637dbfec3`, `a2a9044bc167a35b`, `c248284c0b5de30c` |
| `credit_risk_dataset.csv` | Credit Risk, 32,581 × 12 | Kaggle, `laotse/credit-risk-dataset` — Tse (2020), CC0 licence | `ce3c6d2167717bf1` |

**How they were verified (13 Dec 2026).** The UCI archives were downloaded in a browser and
unzipped there, and each extracted file's SHA-256 was recorded; the files here match those values
exactly. The Kaggle CSV was downloaded from Kaggle directly. Earlier working copies obtained from
GitHub mirrors were checked against these official files and found byte-identical, so no result
changed.

The module's Food dataset has no single canonical public file or target, so it was assessed
qualitatively in the paper rather than run.
