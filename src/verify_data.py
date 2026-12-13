"""Check that every data file is byte-identical to the official UCI / Kaggle download.

Reference SHA-256 values were computed from the official archives:
  * UCI car+evaluation.zip  (https://archive.ics.uci.edu/dataset/19/car+evaluation)
  * UCI adult.zip           (https://archive.ics.uci.edu/dataset/2/adult)
  * Kaggle laotse/credit-risk-dataset (credit_risk_dataset.csv)
Run this first; the experiment scripts assume it passes.
"""
import hashlib, os, sys

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OFFICIAL = {
    "car.data": ("UCI Car Evaluation", "b703a9ac69f11e64ce8c223c0a40de4d2e9d769f7fb20be5f8f2e8a619893d83"),
    "adult.data": ("UCI Adult (train)", "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d"),
    "adult.test": ("UCI Adult (test)", "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05"),
    "adult.names": ("UCI Adult (description)", "c248284c0b5de30c9e1958d6cdd168a34a654758b620e68f46aefa83fc0a576a"),
    "credit_risk_dataset.csv": ("Kaggle Credit Risk", "ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8"),
}

ok = True
for fn, (label, want) in OFFICIAL.items():
    path = os.path.join(DATA, fn)
    got = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else "missing"
    match = got == want
    ok &= match
    print(f"{'OK  ' if match else 'FAIL'} {fn:26s} {label:26s} {got[:16]}")
sys.exit(0 if ok else 1)
