"""Stage 1 - screen every candidate dataset for suitability to rule-based AI.

For each dataset that could be obtained (Car Evaluation, Credit Risk, Adult) we measure:
  * size, attribute mix, missing values, class imbalance;
  * the *consistency ceiling*: the best accuracy ANY crisp rule set over the (discretised)
    attributes could reach, i.e. sum over identical attribute vectors of the majority label
    count / n.  A ceiling well below 100 % means irreducible conflict for crisp rules;
    (note: when almost every vector is unique the ceiling is trivially high, so we also report
    the share of the discretised input space that the data actually covers);
  * 10-fold stratified CV of three rule-based learners: ZeroR, OneR and PRISM.
    Numeric attributes are discretised into 5 equal-frequency bins fitted on each training
    fold only.  PRISM is pre-pruned (min_cov=10, min_precision=0.9) on the noisy datasets,
    otherwise it produces thousands of single-instance rules.
The Food dataset is assessed qualitatively in the paper (no single canonical file / target).
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(__file__))
from rbai.data import load_car, load_credit, load_adult, scores, RESULTS
from rbai.induction import Encoder, Prism, OneR, Majority, QuantileDiscretiser


def discretise(train: pd.DataFrame, test: pd.DataFrame, cat, num):
    tr, te = pd.DataFrame(index=train.index), pd.DataFrame(index=test.index)
    for c in cat:
        tr[c] = train[c].astype(str).fillna("missing"); te[c] = test[c].astype(str).fillna("missing")
    for c in num:
        q = QuantileDiscretiser(5).fit(train[c].to_numpy(float))
        tr[c] = q.transform(train[c].to_numpy(float)); te[c] = q.transform(test[c].to_numpy(float))
    return tr, te


def profile(name, d, cat, num, target, classes):
    attrs = cat + num
    full, _ = discretise(d, d.iloc[:1], cat, num)
    key = full.astype(str).agg("|".join, axis=1)
    g = pd.crosstab(key, d[target])
    ceiling = g.max(axis=1).sum() / len(d)
    vc = d[target].value_counts()
    space = float(np.prod([full[a].nunique() for a in attrs]))
    return {
        "dataset": name, "instances": len(d), "attributes": len(attrs),
        "categorical": len(cat), "numeric": len(num),
        "classes": len(classes),
        "missing_cells_pct": 100 * (d[attrs].isna().sum().sum() + (d[attrs] == "?").sum().sum())
                             / (len(d) * len(attrs)),
        "majority_share_pct": 100 * vc.max() / len(d),
        "imbalance_ratio": vc.max() / vc.min(),
        "distinct_attribute_vectors": int(len(g)),
        "consistency_ceiling_pct": 100 * ceiling,
        "unique_vector_pct": 100 * len(g) / len(d),
        "input_space_size": space,
        "input_space_coverage_pct": 100 * len(g) / space,
    }


def cv_rule_learners(name, d, cat, num, target, classes, noisy, seed=42):
    attrs = cat + num
    y_all = np.array([classes.index(v) for v in d[target]])
    res = {m: [] for m in ["ZeroR", "OneR", "PRISM"]}
    extra = {"PRISM_rules": [], "PRISM_conditions": [], "PRISM_default_used": [], "PRISM_fit_s": [],
             "OneR_attr": []}
    skf = StratifiedKFold(10, shuffle=True, random_state=seed)
    for tr, te in skf.split(d, y_all):
        dtr, dte = discretise(d.iloc[tr], d.iloc[te], cat, num)
        enc = Encoder().fit(dtr[attrs].values.tolist(), attrs)
        Xtr, Xte = enc.transform(dtr[attrs].values.tolist()), enc.transform(dte[attrs].values.tolist())
        ytr, yte = y_all[tr], y_all[te]
        lbl = list(range(len(classes)))
        for mname, model in [("ZeroR", Majority()), ("OneR", OneR()),
                             ("PRISM", Prism(min_cov=10, min_precision=0.9) if noisy else Prism())]:
            t = time.time(); model.fit(Xtr, ytr); ft = time.time() - t
            res[mname].append(scores(yte, model.predict(Xte), lbl))
            if mname == "PRISM":
                extra["PRISM_rules"].append(model.n_rules); extra["PRISM_conditions"].append(model.n_conditions)
                extra["PRISM_default_used"].append(model.default_used_); extra["PRISM_fit_s"].append(ft)
            if mname == "OneR":
                extra["OneR_attr"].append(attrs[model.attr_])
    summary = {}
    for m, lst in res.items():
        df = pd.DataFrame(lst)
        summary[m] = {k: float(df[k].mean()) for k in ["accuracy", "balanced_accuracy", "macro_f1", "kappa"]}
        summary[m].update({k + "_sd": float(df[k].std()) for k in ["accuracy", "macro_f1"]})
    summary["PRISM"].update({
        "rules": float(np.mean(extra["PRISM_rules"])),
        "conditions": float(np.mean(extra["PRISM_conditions"])),
        "default_used_pct": 100 * float(np.mean(extra["PRISM_default_used"])),
        "fit_seconds": float(np.mean(extra["PRISM_fit_s"])),
        "pruned": noisy})
    summary["OneR"]["chosen_attribute"] = max(set(extra["OneR_attr"]), key=extra["OneR_attr"].count)
    return summary


def main():
    out = {}
    rows = []
    for name, loader, noisy in [("Car Evaluation", load_car, False),
                                ("Credit Risk", load_credit, True),
                                ("Adult", load_adult, True)]:
        d, cat, num, target, classes = loader()
        prof = profile(name, d, cat, num, target, classes)
        t = time.time()
        cv = cv_rule_learners(name, d, cat, num, target, classes, noisy)
        prof["cv"] = cv
        out[name] = prof
        rows.append({**{k: v for k, v in prof.items() if k != "cv"},
                     "ZeroR_acc": cv["ZeroR"]["accuracy"], "OneR_acc": cv["OneR"]["accuracy"],
                     "OneR_attr": cv["OneR"]["chosen_attribute"],
                     "PRISM_acc": cv["PRISM"]["accuracy"], "PRISM_macroF1": cv["PRISM"]["macro_f1"],
                     "PRISM_kappa": cv["PRISM"]["kappa"], "PRISM_bal_acc": cv["PRISM"]["balanced_accuracy"],
                     "PRISM_rules": cv["PRISM"]["rules"], "PRISM_default_pct": cv["PRISM"]["default_used_pct"]})
        print(f"{name}: done in {time.time() - t:.1f}s")
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS, "screening.json"), "w"), indent=2)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "screening.csv"), index=False)
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
