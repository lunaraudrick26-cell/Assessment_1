# Knowledge-engineered vs induced rules: Car Evaluation

Code, data and results for a rule-based (RB) AI experiment comparing two RB systems:

* **System A** – a forward-chaining production-rule expert system (working memory, recognise–act
  cycle, conflict resolution by refractoriness → salience → specificity → order, explanation traces).
  Its 51 rules were written a priori from domain reasoning and committed before any evaluation
  (see the first commit). `src/rbai/expert_system.py`
* **System B** – PRISM modular rule induction (Cendrowska, 1987), implemented from scratch, with an
  optional pre-pruned variant. `src/rbai/induction.py` (also OneR and ZeroR baselines).

**Research question:** can a hand-crafted forward-chaining expert system that never sees labelled data
classify car acceptability as well as PRISM-induced rules, and how do they compare on minority classes,
rule-base size, data requirements and robustness to label noise?

## Repository layout

```
data/          official data files, unmodified (see "Data" below)
src/
  rbai/expert_system.py   System A: engine + car knowledge base
  rbai/induction.py       System B: PRISM; OneR, ZeroR, encoder, quantile discretiser
  rbai/data.py            loaders + metrics
  verify_data.py          checks every data file is byte-identical to the official download
  screen_datasets.py      Stage 1: screens all candidate datasets
  run_car_experiments.py  Stage 2: E1 CV comparison, E2 learning curve, E3 label noise, E4 errors
  make_figures.py         result figures
results/       all CSV/JSON outputs, rule listings, figures
```

## Data

Every file in `data/` is the official original, byte for byte; `python src/verify_data.py` checks
the SHA-256 of each against the official download.

| File | Dataset | Source |
|---|---|---|
| `car.data` | Car Evaluation, 1,728 × 7 | UCI ML Repository — Bohanec (1988), doi:10.24432/C5JP48 |
| `adult.data`, `adult.test` | Adult, 32,561 + 16,281 rows | UCI ML Repository — Becker & Kohavi (1996), doi:10.24432/C5XW20 |
| `credit_risk_dataset.csv` | Credit Risk, 32,581 × 12 | Kaggle `laotse/credit-risk-dataset` — Tse (2020), CC0 |

The Food dataset has no single canonical public file or target, so it was assessed qualitatively.

## Reproduce

```bash
pip install -r requirements.txt
python src/verify_data.py            # all four files must print OK
python src/screen_datasets.py        # ~40 s
python src/run_car_experiments.py    # ~30 s
python src/make_figures.py
```

All random seeds are fixed (screening 42, experiments 2026).

## Headline results (10 × 10-fold CV)

| | Expert system (A) | PRISM (B) |
|---|---|---|
| Accuracy | 0.906 | 0.905 |
| Macro-F1 | 0.719 | 0.778 |
| Cohen's kappa | 0.791 | 0.773 |
| Rules | 51 | 219 |
| Labelled data needed | none | yes |

Accuracy difference not significant (corrected resampled t-test p = 0.90; McNemar p = 0.95).
PRISM is better on the rare `vgood` class; the expert system wins with fewer than ~1,200 training
cases and with 5 % or more label noise.

## Analysis

**Overall.** The 51 hand-written rules match PRISM's 219 induced rules on accuracy (90.6 % vs 90.5 %)
and kappa (0.79 vs 0.77) without seeing a single labelled example. PRISM scores higher on macro-F1
(0.78 vs 0.72) almost entirely because it recognises more of the rare `vgood` cars (recall 0.67 vs
0.325); the expert system's top-grade rule is too cautious. PRISM's two strongest induced rules
(`persons = 2 → unacc`, `safety = low → unacc`) are exactly the expert system's two veto rules.

![Confusion matrices](results/figures/fig3_confusion.png)

**Error types.** The expert system's errors are ordinal and conservative: 119 of its 162 errors on the
full data underestimate the true grade, and none is more than two grades out. PRISM's rules average
5.3 of 6 possible conditions, so 7.1 % of unseen cars match no rule and fall to the default class
`unacc` — the source of its least plausible errors (29 % of `vgood` cars rated `unacc`).

![Learning curve](results/figures/fig1_learning_curve.png)

**Data requirements (E2).** With 17 training cars PRISM reaches 69.4 % accuracy and with 173 cars
80.6 %, while the expert system stays at ~90.6 %. PRISM overtakes it on macro-F1 only with at least
1,210 training cars (70 % of the whole domain).

![Label noise](results/figures/fig2_label_noise.png)

**Robustness (E3).** The expert system is unaffected by label noise because it never reads labels.
PRISM falls from 90.2 % to 72.5 % accuracy at 30 % noise while its rule base grows from 219 to 986
rules, and is already below the expert system at 5 % noise. Pre-pruning (min. coverage 3, precision
0.8) gives the best clean-data result (92.6 % accuracy, macro-F1 0.815, 95 rules) but degrades faster
than plain PRISM beyond 15 % noise.

**Limitations.** Car Evaluation is synthetic and noise-free, so expert knowledge is easier to state
than in most real domains; System A reflects one knowledge engineer's judgement; PRISM is one of
several rule inducers (RIPPER or CN2 would likely narrow the minority-class gap).

## Dataset screening (why Car Evaluation)

`results/screening.csv` – Car Evaluation is the only dataset that is fully symbolic, noise-free and
covers 100 % of its input space (a complete truth table), which allows a knowledge-engineered
system to be built and its errors traced. Credit Risk (runner-up) and Adult are mostly numeric,
noisy and cover < 0.1 % of their discretised input space.
