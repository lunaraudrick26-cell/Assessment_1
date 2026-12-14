"""Dataset loaders and evaluation helpers shared by the experiment scripts."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             balanced_accuracy_score, precision_recall_fscore_support)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")

CAR_CLASSES = ["unacc", "acc", "good", "vgood"]
CAR_ATTRS = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]

ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
              "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
              "hours_per_week", "native_country", "income"]


def load_car():
    """UCI car.data (official file, no header): 6 attributes + class."""
    d = pd.read_csv(os.path.join(DATA, "car.data"), header=None, dtype=str,
                    names=CAR_ATTRS + ["target"])
    return d, CAR_ATTRS, [], "target", CAR_CLASSES


def load_credit():
    d = pd.read_csv(os.path.join(DATA, "credit_risk_dataset.csv"))
    d["target"] = d["loan_status"].map({0: "non_default", 1: "default"})
    cat = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
    num = ["person_age", "person_income", "person_emp_length", "loan_amnt", "loan_int_rate",
           "loan_percent_income", "cb_person_cred_hist_length"]
    return d, cat, num, "target", ["non_default", "default"]


def load_adult():
    """UCI adult.data + adult.test (official files). adult.test starts with a
    '|1x3 Cross validator' line and its labels end in '.', which is stripped."""
    kw = dict(header=None, names=ADULT_COLS, skipinitialspace=True)
    tr = pd.read_csv(os.path.join(DATA, "adult.data"), **kw)
    te = pd.read_csv(os.path.join(DATA, "adult.test"), skiprows=1, **kw)
    d = pd.concat([tr, te], ignore_index=True)
    d["target"] = d["income"].str.replace(".", "", regex=False)
    cat = ["workclass", "education", "marital_status", "occupation", "relationship", "race",
           "sex", "native_country"]
    num = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    return d, cat, num, "target", ["<=50K", ">50K"]


def scores(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }
    for lab, pi, ri, fi in zip(labels, p, r, f):
        out[f"P_{lab}"], out[f"R_{lab}"], out[f"F1_{lab}"] = pi, ri, fi
    return out
