# Knowledge-engineered vs induced rules: Car Evaluation

Code, data and paper for a rule-based (RB) AI experiment comparing two RB systems:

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
data/      official files: car.data (UCI), adult.data/.test/.names (UCI), credit_risk_dataset.csv (Kaggle)
           + CHECKSUMS.sha256, DATA_SOURCES.md
src/
  rbai/expert_system.py   System A: engine + car knowledge base
  rbai/induction.py       System B: PRISM; OneR, ZeroR, encoder, quantile discretiser
  rbai/data.py            loaders + metrics
  verify_data.py          checks every data file is byte-identical to the official download
  screen_datasets.py      Stage 1: screens all candidate datasets
  run_car_experiments.py  Stage 2: E1 CV comparison, E2 learning curve, E3 label noise, E4 errors
  make_figures.py         figures used in the paper
results/   all CSV/JSON outputs, rule listings, figures
paper/     RB_AI_Car_Evaluation_Paper.docx / .pdf (two-column), build_paper.js, content.js
```

## Reproduce

```bash
pip install -r requirements.txt
python src/verify_data.py           # all five files must print OK
python src/screen_datasets.py        # ~40 s
python src/run_car_experiments.py    # ~30 s
python src/make_figures.py
cd paper && node build_paper.js      # rebuild the Word paper (needs `npm install docx`)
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
PRISM is better on the rare `vgood` class; the expert system wins with < ~1,200 training cases
and with ≥ 5 % label noise. See `paper/` for the full analysis.

## Data provenance

All data are the official originals from the UCI Machine Learning Repository and Kaggle,
verified by SHA-256 (see `data/DATA_SOURCES.md`).

## Dataset screening (why Car Evaluation)

`results/screening.csv` – Car Evaluation is the only dataset that is fully symbolic, noise-free and
covers 100 % of its input space (a complete truth table), which allows a knowledge-engineered
system to be built and its errors traced. Credit Risk (runner-up) and Adult are mostly numeric,
noisy and cover < 0.1 % of their discretised input space. The Food dataset was assessed qualitatively.
