"""Stage 2 - main experiments on Car Evaluation.

RQ: Can a knowledge-engineered forward-chaining expert system (System A, no training data)
    match a data-driven PRISM rule inducer (System B) in classifying car acceptability,
    and how do the two compare on minority classes, rule-base size, data requirements and
    robustness to noisy training labels?

E1  10 x 10-fold stratified CV: accuracy, balanced accuracy, macro-F1, Cohen's kappa,
    per-class P/R/F1, rule-base size, default-rule usage, timing.
    Significance: corrected resampled t-test (Nadeau & Bengio 2003) over the 100 folds,
    and McNemar's test on the pooled predictions of the first 10-fold run (Dietterich 1998).
E2  Learning curve: PRISM trained on 1 %..90 % of the data (30 random repeats each),
    tested on the remainder; System A evaluated on the same test instances.
E3  Label-noise robustness: 0-30 % of TRAINING labels flipped to another class; clean test.
E4  Error analysis / complementarity of the two systems and the rules PRISM rediscovers.
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from rbai.data import load_car, scores, RESULTS, CAR_CLASSES, CAR_ATTRS
from rbai.expert_system import CarExpertSystem
from rbai.induction import Encoder, Prism, OneR, Majority

SEED = 2026
L = CAR_CLASSES
LBL = list(range(len(L)))

d, _, _, target, _ = load_car()
ROWS = d[CAR_ATTRS].values.tolist()
RECS = d[CAR_ATTRS].to_dict("records")
Y = np.array([L.index(v) for v in d[target]])
ES = CarExpertSystem()
t0 = time.perf_counter()
ES_PRED = np.array([L.index(p) for p in ES.predict(RECS)])
ES_TIME_PER_INST = (time.perf_counter() - t0) / len(RECS)


def encode(tr, te):
    enc = Encoder().fit([ROWS[i] for i in tr], CAR_ATTRS)
    return enc, enc.transform([ROWS[i] for i in tr]), enc.transform([ROWS[i] for i in te])


def corrected_t(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test."""
    diffs = np.asarray(diffs); k = len(diffs)
    var = diffs.var(ddof=1)
    t = diffs.mean() / np.sqrt((1 / k + n_test / n_train) * var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


# ------------------------------------------------------------------------------ E1
def e1():
    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=SEED)
    recs = {m: [] for m in ["ES", "PRISM", "OneR", "ZeroR"]}
    cms = {m: np.zeros((4, 4), int) for m in recs}
    extra = {"rules": [], "conds": [], "default": [], "fit": [], "pred": []}
    first_run = {"ES": np.empty(len(Y), int), "PRISM": np.empty(len(Y), int)}
    for f, (tr, te) in enumerate(rskf.split(ROWS, Y)):
        enc, Xtr, Xte = encode(tr, te)
        yte = Y[te]
        preds = {"ES": ES_PRED[te]}
        t = time.perf_counter(); m = Prism().fit(Xtr, Y[tr]); extra["fit"].append(time.perf_counter() - t)
        t = time.perf_counter(); preds["PRISM"] = m.predict(Xte)
        extra["pred"].append((time.perf_counter() - t) / len(te))
        extra["rules"].append(m.n_rules); extra["conds"].append(m.n_conditions)
        extra["default"].append(m.default_used_)
        preds["OneR"] = OneR().fit(Xtr, Y[tr]).predict(Xte)
        preds["ZeroR"] = Majority().fit(Xtr, Y[tr]).predict(Xte)
        for k, p in preds.items():
            recs[k].append({"fold": f, **scores(yte, p, LBL)})
            cms[k] += confusion_matrix(yte, p, labels=LBL)
        if f < 10:
            first_run["ES"][te] = preds["ES"]; first_run["PRISM"][te] = preds["PRISM"]

    per_fold = pd.concat([pd.DataFrame(v).assign(system=k) for k, v in recs.items()])
    per_fold.to_csv(os.path.join(RESULTS, "e1_per_fold.csv"), index=False)
    metric_cols = [c for c in per_fold.columns if c not in ("fold", "system")]
    summary = per_fold.groupby("system")[metric_cols].agg(["mean", "std"])
    summary.to_csv(os.path.join(RESULTS, "e1_summary.csv"))

    n_te = len(Y) // 10; n_tr = len(Y) - n_te
    tests = {}
    for met in ["accuracy", "macro_f1", "kappa", "balanced_accuracy"]:
        a = per_fold[per_fold.system == "ES"][met].to_numpy()
        b = per_fold[per_fold.system == "PRISM"][met].to_numpy()
        t, p = corrected_t(a - b, n_tr, n_te)
        tests[met] = {"mean_diff_ES_minus_PRISM": float((a - b).mean()), "t": t, "p": p}
    es_ok = first_run["ES"] == Y; pr_ok = first_run["PRISM"] == Y
    b01 = int((es_ok & ~pr_ok).sum()); b10 = int((~es_ok & pr_ok).sum())
    chi = (abs(b01 - b10) - 1) ** 2 / (b01 + b10) if b01 + b10 else 0.0
    tests["mcnemar_first_run"] = {"ES_right_PRISM_wrong": b01, "PRISM_right_ES_wrong": b10,
                                  "both_right": int((es_ok & pr_ok).sum()),
                                  "both_wrong": int((~es_ok & ~pr_ok).sum()),
                                  "chi2": chi, "p": float(stats.chi2.sf(chi, 1))}
    complexity = {
        "ES": {"rules": ES.n_rules, "conditions": ES.n_conditions,
               "avg_conditions_per_rule": ES.n_conditions / ES.n_rules,
               "default_used_pct": 0.0, "fit_s": 0.0, "predict_ms_per_instance": 1000 * ES_TIME_PER_INST},
        "PRISM": {"rules": float(np.mean(extra["rules"])), "rules_sd": float(np.std(extra["rules"], ddof=1)),
                  "conditions": float(np.mean(extra["conds"])),
                  "avg_conditions_per_rule": float(np.sum(extra["conds"]) / np.sum(np.array(extra["rules"]) - 1)),
                  "default_used_pct": 100 * float(np.mean(extra["default"])),
                  "fit_s": float(np.mean(extra["fit"])),
                  "predict_ms_per_instance": 1000 * float(np.mean(extra["pred"]))},
    }
    # Full-data evaluation of System A (legitimate: it never sees labels)
    es_full = scores(Y, ES_PRED, LBL)
    json.dump({"tests": tests, "complexity": complexity, "es_full_data": es_full,
               "confusion": {k: v.tolist() for k, v in cms.items()}},
              open(os.path.join(RESULTS, "e1_tests_complexity.json"), "w"), indent=2)
    return summary, tests, complexity, cms


# ------------------------------------------------------------------------------ E2
def e2(repeats=30):
    rng = np.random.default_rng(SEED)
    fracs = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
    out = []
    for fr in fracs:
        for r in range(repeats):
            n_tr = max(4, int(round(fr * len(Y))))
            idx = rng.permutation(len(Y)); tr, te = idx[:n_tr], idx[n_tr:]
            enc, Xtr, Xte = encode(tr, te)
            m = Prism().fit(Xtr, Y[tr]); p = m.predict(Xte)
            sp, se = scores(Y[te], p, LBL), scores(Y[te], ES_PRED[te], LBL)
            out.append({"train_fraction": fr, "n_train": n_tr, "repeat": r,
                        "PRISM_accuracy": sp["accuracy"], "PRISM_macro_f1": sp["macro_f1"],
                        "ES_accuracy": se["accuracy"], "ES_macro_f1": se["macro_f1"],
                        "PRISM_rules": m.n_rules, "PRISM_default_pct": 100 * m.default_used_})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RESULTS, "e2_learning_curve_raw.csv"), index=False)
    agg = df.groupby(["train_fraction", "n_train"]).agg(["mean", "std"]).drop(columns="repeat")
    agg.to_csv(os.path.join(RESULTS, "e2_learning_curve.csv"))
    return agg


# ------------------------------------------------------------------------------ E3
def e3():
    rng = np.random.default_rng(SEED)
    rates = [0.0, 0.05, 0.10, 0.20, 0.30]
    out = []
    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=SEED)
    splits = list(rskf.split(ROWS, Y))
    for rate in rates:
        for f, (tr, te) in enumerate(splits):
            ytr = Y[tr].copy()
            flip = rng.random(len(ytr)) < rate
            ytr[flip] = (ytr[flip] + rng.integers(1, 4, flip.sum())) % 4    # a different class
            enc, Xtr, Xte = encode(tr, te)
            row = {"noise_rate": rate, "fold": f}
            for name, model in [("PRISM", Prism()), ("PRISM_pruned", Prism(min_cov=3, min_precision=0.8))]:
                p = model.fit(Xtr, ytr).predict(Xte)
                s = scores(Y[te], p, LBL)
                row[f"{name}_accuracy"], row[f"{name}_macro_f1"] = s["accuracy"], s["macro_f1"]
                row[f"{name}_rules"] = model.n_rules
            s = scores(Y[te], ES_PRED[te], LBL)
            row["ES_accuracy"], row["ES_macro_f1"] = s["accuracy"], s["macro_f1"]
            out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RESULTS, "e3_noise_raw.csv"), index=False)
    agg = df.drop(columns="fold").groupby("noise_rate").agg(["mean", "std"])
    agg.to_csv(os.path.join(RESULTS, "e3_noise.csv"))
    return agg


# ------------------------------------------------------------------------------ E4
def e4():
    enc = Encoder().fit(ROWS, CAR_ATTRS)
    X = enc.transform(ROWS)
    m = Prism().fit(X, Y)
    with open(os.path.join(RESULTS, "prism_rules_full_data.txt"), "w") as fh:
        fh.write(m.rules_as_text(enc, L))
    with open(os.path.join(RESULTS, "expert_system_rules.txt"), "w") as fh:
        fh.write("\n".join(str(r) + (f"    # {r.note}" if r.note else "") for r in ES.rules))
        fh.write("\n\n# Example explanation traces\n")
        for i in [0, 1023, 1700, 1727]:
            fh.write(ES.explain(RECS[i]) + "\n\n")
    # where do System A's errors come from?
    err = pd.DataFrame(RECS).assign(true=[L[i] for i in Y], es=[L[i] for i in ES_PRED])
    traces = []
    for rec in RECS:
        res = ES.engine.infer(rec)
        traces.append({r.conclusion[0]: r.conclusion[1] for r in res.trace})
    tr = pd.DataFrame(traces)
    err = pd.concat([err, tr[["PRICE", "COMFORT", "TECH"]]], axis=1)
    wrong = err[err.true != err.es]
    by_pair = wrong.groupby(["true", "es"]).size().rename("n").reset_index()
    by_tech = wrong.groupby(["PRICE", "TECH", "true", "es"]).size().rename("n").reset_index() \
                   .sort_values("n", ascending=False)
    by_pair.to_csv(os.path.join(RESULTS, "e4_es_error_pairs.csv"), index=False)
    by_tech.to_csv(os.path.join(RESULTS, "e4_es_error_by_concept.csv"), index=False)
    # direction of ES errors (ordinal): under- vs over-estimation
    under = int((ES_PRED < Y).sum()); over = int((ES_PRED > Y).sum())
    top = m.rules_[:5]
    info = {"prism_full_rules": m.n_rules,
            "prism_top_rules": [(" AND ".join(f"{CAR_ATTRS[a]}={enc.decode(a, v)}" for a, v in r.conditions),
                                 L[r.label], r.cov) for r in top],
            "es_under_estimates": under, "es_over_estimates": over,
            "es_errors_total": int((ES_PRED != Y).sum())}
    json.dump(info, open(os.path.join(RESULTS, "e4_error_analysis.json"), "w"), indent=2)
    return info, by_pair, by_tech.head(10)


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    s, t, c, cms = e1()
    pd.set_option("display.width", 200)
    print(s.T.to_string()); print(json.dumps(t, indent=1)); print(json.dumps(c, indent=1))
    print({k: v.tolist() for k, v in cms.items()})
    print(e2()[["PRISM_accuracy", "ES_accuracy", "PRISM_macro_f1", "ES_macro_f1", "PRISM_rules", "PRISM_default_pct"]].to_string())
    print(e3().to_string())
    info, pairs, tech = e4()
    print(json.dumps(info, indent=1)); print(pairs.to_string()); print(tech.to_string())
