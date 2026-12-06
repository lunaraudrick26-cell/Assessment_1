"""System A - a knowledge-engineered, forward-chaining production-rule expert system.

Architecture (classic production system, cf. Buchanan & Shortliffe 1984; Jackson 1999):
  * Working memory  - a dict of facts (attribute -> value), seeded with one car's attributes.
  * Rule base       - IF-THEN productions.  Each rule has a set of (fact, allowed-values)
                      conditions, one conclusion (fact, value), a salience and a name.
  * Inference engine- data-driven forward chaining with a recognise-act cycle:
                      match -> build conflict set -> resolve conflict -> fire -> repeat
                      until quiescence or a goal fact ('CAR') is asserted.
  * Conflict resolution - (1) refractoriness (a rule fires at most once),
                          (2) highest salience first (knock-out rules beat ordinary ones),
                          (3) specificity (more conditions first), (4) rule order.
  * Explanation     - every firing is logged so a 'how' trace can be printed.

Knowledge base: the concept hierarchy (PRICE, COMFORT, TECH -> CAR) follows the published
DEX structure of Bohanec & Rajkovic (1990).  The *utility functions* inside each node were NOT
taken from the dataset or from DEX; they were written a priori from domain reasoning, encoded as
ordinal decision tables and compiled into explicit IF-THEN rules (one rule per table cell),
mirroring how DEX itself stores knowledge.  No labelled example is used to build System A.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from itertools import product
import time

# ----------------------------------------------------------------------------------------
# Generic production-system engine
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    name: str
    conditions: tuple          # tuple of (fact, frozenset(allowed values))
    conclusion: tuple          # (fact, value)
    salience: int = 0
    note: str = ""

    def matches(self, wm: dict) -> bool:
        return all(f in wm and wm[f] in allowed for f, allowed in self.conditions)

    def __str__(self):
        conds = " AND ".join(
            f"{f} = {next(iter(v))}" if len(v) == 1 else f"{f} in {{{', '.join(sorted(v))}}}"
            for f, v in self.conditions)
        return f"[{self.name}] IF {conds} THEN {self.conclusion[0]} = {self.conclusion[1]}"


@dataclass
class InferenceResult:
    conclusion: str | None
    trace: list = field(default_factory=list)
    cycles: int = 0


class ForwardChainingEngine:
    def __init__(self, rules: list[Rule], goal: str):
        self.rules = list(rules)
        self.goal = goal
        self._order = {r.name: i for i, r in enumerate(self.rules)}

    def infer(self, facts: dict, max_cycles: int = 100) -> InferenceResult:
        wm = dict(facts)
        fired: set[str] = set()
        trace, cycles = [], 0
        while cycles < max_cycles:
            cycles += 1
            # MATCH: rules whose conditions hold and whose conclusion fact is still unknown
            conflict_set = [r for r in self.rules
                            if r.name not in fired and r.conclusion[0] not in wm and r.matches(wm)]
            if not conflict_set:
                break                                   # quiescence
            # CONFLICT RESOLUTION: salience > specificity > textual order
            rule = min(conflict_set,
                       key=lambda r: (-r.salience, -len(r.conditions), self._order[r.name]))
            # ACT
            fired.add(rule.name)
            wm[rule.conclusion[0]] = rule.conclusion[1]
            trace.append(rule)
            if rule.conclusion[0] == self.goal:
                break
        return InferenceResult(wm.get(self.goal), trace, cycles)


# ----------------------------------------------------------------------------------------
# Car-evaluation knowledge base (a priori, domain-derived)
# ----------------------------------------------------------------------------------------
ORD = {  # ordinal 'goodness' of each raw attribute value from a buyer's perspective
    "buying":   {"vhigh": 0, "high": 1, "med": 2, "low": 3},
    "maint":    {"vhigh": 0, "high": 1, "med": 2, "low": 3},
    "doors":    {"2": 0, "3": 1, "4": 2, "5more": 2},
    "persons":  {"2": 0, "4": 1, "more": 2},
    "lug_boot": {"small": 0, "med": 1, "big": 2},
    "safety":   {"low": 0, "med": 1, "high": 2},
}
PRICE_LV   = ["vhigh", "high", "med", "low"]        # 0..3 (cheaper is better)
COMFORT_LV = ["low", "acc", "good", "high"]          # 0..3
TECH_LV    = ["poor", "satisf", "good", "vgood"]     # 0..3
CAR_LV     = ["unacc", "acc", "good", "vgood"]


def _price(b: str, m: str) -> str:
    """Ownership cost: purchase and upkeep are equally weighted; a very high value in either
    keeps the overall price at best 'high' (an expensive component cannot be fully offset)."""
    s = ORD["buying"][b] + ORD["maint"][m]                     # 0..6
    lvl = 0 if s <= 1 else 1 if s <= 3 else 2 if s == 4 else 3
    if "vhigh" in (b, m):
        lvl = min(lvl, 1)
    return PRICE_LV[lvl]


def _comfort(d: str, p: str, l: str) -> str:
    """Comfort for a family car: capacity, luggage space and ease of access (doors).
    Seating for more than four in a two-door body is treated as cramped (counts as four)."""
    pp = ORD["persons"][p]
    if d == "2" and p == "more":
        pp = 1
    s = ORD["doors"][d] + pp + ORD["lug_boot"][l]               # 0..6
    lvl = 0 if s <= 1 else 1 if s <= 3 else 2 if s == 4 else 3
    return COMFORT_LV[lvl]


def _tech(c: str, sft: str) -> str:
    """Technical merit combines comfort with safety; safety dominates (low safety -> poor,
    medium safety caps technical merit at 'good')."""
    if sft == "low":
        return "poor"
    ci = COMFORT_LV.index(c)
    if sft == "med":
        return TECH_LV[[0, 1, 1, 2][ci]]
    return TECH_LV[[1, 2, 2, 3][ci]]                         # high safety


def _car(pr: str, te: str) -> str:
    """Overall acceptability: poor technology is never acceptable; otherwise affordability and
    technical merit are traded off additively, with the top grade reserved for cars that are both
    technically excellent and at most medium priced."""
    if te == "poor":
        return "unacc"
    s = PRICE_LV.index(pr) + TECH_LV.index(te)                 # 1..6
    lvl = 0 if s <= 2 else 1 if s <= 4 else 2 if s == 5 else 3
    if pr == "vhigh":
        lvl = min(lvl, 1)
    if lvl == 3 and te != "vgood":
        lvl = 2
    return CAR_LV[lvl]


def _compile_table(name, inputs, domains, func, out_fact):
    """Turn a decision table (Cartesian product of input values -> output) into IF-THEN rules,
    merging cells that share an output on all but one input (simple rule compaction)."""
    cells = {}
    for combo in product(*domains):
        cells[combo] = func(*combo)
    # merge on the LAST input to reduce rule count:  (a, b, *) -> value
    rules, k = [], 0
    groups = {}
    for combo, out in cells.items():
        groups.setdefault((combo[:-1], out), set()).add(combo[-1])
    for (prefix, out), last_vals in groups.items():
        k += 1
        conds = tuple((f, frozenset([v])) for f, v in zip(inputs[:-1], prefix)) + \
                ((inputs[-1], frozenset(last_vals)),)
        rules.append(Rule(f"{name}{k:02d}", conds, (out_fact, out)))
    return rules


def build_car_knowledge_base() -> list[Rule]:
    rules: list[Rule] = []
    # --- Knock-out (veto) rules: high salience, fire before anything else -----------------
    rules.append(Rule("KO1", (("persons", frozenset(["2"])),), ("CAR", "unacc"), salience=100,
                      note="A two-seater cannot serve as a family car."))
    rules.append(Rule("KO2", (("safety", frozenset(["low"])),), ("CAR", "unacc"), salience=100,
                      note="Low safety is unacceptable regardless of price or comfort."))
    # --- Intermediate concepts (decision tables compiled to rules) -----------------------
    rules += _compile_table("PR", ["buying", "maint"],
                            [list(ORD["buying"]), list(ORD["maint"])], _price, "PRICE")
    rules += _compile_table("CO", ["doors", "persons", "lug_boot"],
                            [list(ORD["doors"]), ["4", "more"], list(ORD["lug_boot"])],
                            _comfort, "COMFORT")
    rules += _compile_table("TE", ["COMFORT", "safety"],
                            [COMFORT_LV, ["med", "high"]], _tech, "TECH")
    rules += _compile_table("CA", ["PRICE", "TECH"],
                            [PRICE_LV, TECH_LV], _car, "CAR")
    return rules


class CarExpertSystem:
    """sklearn-like wrapper so System A can be evaluated exactly like System B."""
    name = "Expert system (forward chaining)"

    def __init__(self):
        self.rules = build_car_knowledge_base()
        self.engine = ForwardChainingEngine(self.rules, goal="CAR")
        self.last_traces = []
        self.fit_time_ = 0.0

    def fit(self, X=None, y=None):       # nothing to learn - knowledge is hand-crafted
        return self

    def predict(self, records: list[dict], keep_traces=False):
        out, traces = [], []
        for rec in records:
            res = self.engine.infer(rec)
            out.append(res.conclusion or "unacc")
            if keep_traces:
                traces.append(res)
        self.last_traces = traces
        return out

    def explain(self, record: dict) -> str:
        res = self.engine.infer(record)
        lines = [f"Input: {record}"] + [f"  fired {r}" for r in res.trace]
        lines.append(f"  => CAR = {res.conclusion}  ({res.cycles} recognise-act cycles)")
        return "\n".join(lines)

    @property
    def n_rules(self):
        return len(self.rules)

    @property
    def n_conditions(self):
        return sum(len(r.conditions) for r in self.rules)
