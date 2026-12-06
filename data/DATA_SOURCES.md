# Data sources

| File | Dataset | Original source | Copy obtained from |
|---|---|---|---|
| `car_evaluation.csv` | Car Evaluation (1,728 × 7) | Bohanec (1988), UCI ML Repository, doi:10.24432/C5JP48 | R package `ucidata` (coatless/ucidata, `data/car_eval.rda`), decoded to CSV; class counts verified against UCI (1210/384/69/65) |
| `credit_risk_dataset.csv` | Credit Risk (32,581 × 12) | Tse, L. Kaggle `laotse/credit-risk-dataset` | GitHub mirror gizemnurbektas/CreditRisk-Model; counts verified (7,108 defaults) |
| `adult.csv`, `adult.names` | Adult / Census Income (48,842 × 15, train + test combined) | Becker & Kohavi (1996), UCI, doi:10.24432/C5XW20 | GitHub mirror jbrownlee/Datasets (`adult-all.csv`) |

The module's Food dataset has no single canonical public file or target, so it was assessed
qualitatively in the paper rather than run.
