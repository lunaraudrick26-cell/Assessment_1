"""System B - PRISM modular rule induction (Cendrowska 1987), plus the OneR baseline (Holte 1993).

PRISM is a separate-and-conquer (sequential covering) algorithm.  For every class c:
    E <- training set
    while E still contains instances of class c:
        R <- empty rule 'IF true THEN c';  covered <- E
        repeat
            choose the attribute-value pair (a = v), a not yet used in R, that maximises
            p(c | covered AND a = v)   (ties: larger positive coverage)
            add it to R;  covered <- covered AND a = v
        until R is perfect (precision 1) or no attributes remain
        add R to the rule set;  remove from E the instances of class c covered by R

Optional pre-pruning (needed for noisy data, cf. Bramer's N-Prism / J-pruning family):
    * min_cov  - stop specialising when the candidate's positive coverage would fall below it;
    * min_precision - accept a rule as 'good enough' once precision reaches this value;
    * a rule is kept only if its Laplace accuracy beats the class prior, otherwise
      rule generation for that class stops.

Classification uses an ordered decision list: rules sorted by Laplace accuracy then
coverage; the first matching rule fires; uncovered instances receive the default
(majority) class.  The proportion of test instances that reach the default rule is reported.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class InducedRule:
    conditions: list        # list of (attr_index, value_code)
    label: int
    pos: int                # training instances of label covered when created
    cov: int                # training instances covered when created
    laplace: float

    def mask(self, X):
        m = np.ones(len(X), dtype=bool)
        for a, v in self.conditions:
            m &= X[:, a] == v
        return m


class Encoder:
    """Map categorical columns (strings) to integer codes; unseen values -> -1."""
    def fit(self, rows: list[list[str]], names: list[str]):
        self.names = names
        self.maps = []
        for j in range(len(names)):
            vals = sorted({r[j] for r in rows})
            self.maps.append({v: i for i, v in enumerate(vals)})
        return self

    def transform(self, rows):
        X = np.full((len(rows), len(self.names)), -1, dtype=np.int32)
        for j, mp in enumerate(self.maps):
            for i, r in enumerate(rows):
                X[i, j] = mp.get(r[j], -1)
        return X

    def decode(self, j, code):
        inv = {i: v for v, i in self.maps[j].items()}
        return inv.get(code, "?")


class Prism:
    name = "PRISM (sequential covering)"

    def __init__(self, min_cov: int = 1, min_precision: float = 1.0, max_rules_per_class: int = 10_000):
        self.min_cov = min_cov
        self.min_precision = min_precision
        self.max_rules_per_class = max_rules_per_class

    # ------------------------------------------------------------------ training
    def fit(self, X: np.ndarray, y: np.ndarray):
        n, d = X.shape
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        counts = np.bincount(y, minlength=int(self.classes_.max()) + 1)
        self.default_ = int(np.argmax(counts))
        priors = counts / n
        n_vals = [int(X[:, j].max()) + 1 for j in range(d)]
        rules: list[InducedRule] = []

        for c in self.classes_:
            alive = np.ones(n, dtype=bool)                      # E
            made = 0
            while (alive & (y == c)).any() and made < self.max_rules_per_class:
                covered = alive.copy()
                conds, used = [], set()
                while True:
                    yc = y[covered] == c
                    p, t = int(yc.sum()), int(covered.sum())
                    if t and p / t >= self.min_precision:
                        break
                    best = None
                    Xc = X[covered]
                    for a in range(d):
                        if a in used:
                            continue
                        tot = np.bincount(Xc[:, a], minlength=n_vals[a])
                        pos = np.bincount(Xc[yc, a], minlength=n_vals[a])
                        for v in np.nonzero(pos >= self.min_cov)[0]:
                            prec = pos[v] / tot[v]
                            key = (prec, pos[v])
                            if best is None or key > best[0]:
                                best = (key, a, int(v))
                    if best is None:
                        break
                    _, a, v = best
                    conds.append((a, v)); used.add(a)
                    covered &= X[:, a] == v
                    if len(used) == d:
                        break
                yc = y[covered] == c
                p, t = int(yc.sum()), int(covered.sum())
                if p == 0:
                    break
                lap = (p + 1) / (t + k)
                if self.min_cov > 1 and lap <= priors[c]:
                    break                                       # rule no better than guessing
                rules.append(InducedRule(conds, int(c), p, t, lap))
                made += 1
                alive &= ~(covered & (y == c))                  # remove covered positives
        rules.sort(key=lambda r: (-r.laplace, -r.pos, len(r.conditions)))
        self.rules_ = rules
        return self

    # ------------------------------------------------------------------ inference
    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = np.full(len(X), -1, dtype=np.int64)
        todo = np.ones(len(X), dtype=bool)
        for r in self.rules_:
            if not todo.any():
                break
            m = todo & r.mask(X)
            pred[m] = r.label
            todo &= ~m
        self.default_used_ = float(todo.mean()) if len(X) else 0.0
        pred[todo] = self.default_
        return pred

    @property
    def n_rules(self):
        return len(self.rules_) + 1            # + default rule

    @property
    def n_conditions(self):
        return sum(len(r.conditions) for r in self.rules_)

    def rules_as_text(self, enc: Encoder, classes: list[str]):
        out = []
        for i, r in enumerate(self.rules_, 1):
            cond = " AND ".join(f"{enc.names[a]} = {enc.decode(a, v)}" for a, v in r.conditions) or "TRUE"
            out.append(f"R{i:03d}: IF {cond} THEN class = {classes[r.label]}"
                       f"   (cov={r.cov}, pos={r.pos}, laplace={r.laplace:.3f})")
        out.append(f"DEFAULT: class = {classes[self.default_]}")
        return "\n".join(out)


class OneR:
    """Holte's 1R: one rule set testing a single attribute."""
    name = "OneR baseline"

    def fit(self, X, y):
        best = None
        k = int(y.max()) + 1
        for a in range(X.shape[1]):
            nv = int(X[:, a].max()) + 1
            table = np.zeros((nv, k), dtype=int)
            np.add.at(table, (X[:, a], y), 1)
            err = int(table.sum() - table.max(axis=1).sum())
            if best is None or err < best[0]:
                best = (err, a, table.argmax(axis=1))
        self.attr_, self.map_ = best[1], best[2]
        self.default_ = int(np.bincount(y).argmax())
        return self

    def predict(self, X):
        v = X[:, self.attr_]
        ok = (v >= 0) & (v < len(self.map_))
        out = np.full(len(X), self.default_)
        out[ok] = self.map_[v[ok]]
        return out

    @property
    def n_rules(self):
        return len(self.map_)


class Majority:
    name = "Majority class (ZeroR)"
    def fit(self, X, y):
        self.c_ = int(np.bincount(y).argmax()); return self
    def predict(self, X):
        return np.full(len(X), self.c_)
    n_rules = 1


# ------------------------------------------------------------------ preprocessing
class QuantileDiscretiser:
    """Equal-frequency binning fitted on training data only (avoids test leakage).
    Missing values become their own category."""
    def __init__(self, bins=5):
        self.bins = bins

    def fit(self, col: np.ndarray):
        x = col[~np.isnan(col)]
        qs = np.unique(np.quantile(x, np.linspace(0, 1, self.bins + 1)[1:-1]))
        self.edges_ = qs
        return self

    def transform(self, col):
        out = np.searchsorted(self.edges_, col, side="right").astype(object)
        labels = [f"b{i}" for i in range(len(self.edges_) + 1)]
        res = np.array([labels[i] for i in out.astype(int)], dtype=object)
        res[np.isnan(col)] = "missing"
        return res
