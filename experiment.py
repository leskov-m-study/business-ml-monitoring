"""Reproducible, synthetic credit-risk classification and monitoring."""

import math
import random
from collections import Counter
from dataclasses import dataclass, replace
from statistics import mean

AGE_SHIFT = 5
TARGET_SHARE = 0.12
WINDOW_SIZE = 1000


@dataclass(frozen=True)
class Application:
    age: int
    debt_ratio: float
    late_payments: int
    sex: str
    risky: int

    def features(self):
        return (1, (self.age - 40) / 10, (self.debt_ratio - 0.5) * 4,
                self.late_payments - 1)


def sigmoid(value):
    return 1 / (1 + math.exp(-value))


def generate(rng, size):
    applications = []
    for _ in range(size):
        sex = rng.choice(("female", "male"))
        age = min(70, max(18, round(rng.gauss(40, 9))))
        debt = rng.betavariate(3, 3) + (0.06 if sex == "female" else 0)
        late = rng.choices((0, 1, 2, 3), (55, 25, 13, 7))[0]
        row = Application(age, debt, late, sex, 0)
        _, age_scaled, debt_scaled, late_scaled = row.features()
        risk = sigmoid(-0.15 - 1.1 * age_scaled + 2.8 * debt_scaled + 2.4 * late_scaled)
        applications.append(replace(row, risky=int(rng.random() < risk)))
    return applications


@dataclass
class LogisticModel:
    weights: list[float]

    @classmethod
    def train(cls, rows):
        observations = [(row.features(), row.risky) for row in rows]
        weights = [0.0] * len(observations[0][0])
        for _ in range(250):
            gradient = [0.0] * len(weights)
            for features, actual in observations:
                error = sigmoid(sum(w * x for w, x in zip(weights, features))) - actual
                for index, value in enumerate(features):
                    gradient[index] += error * value
            weights = [w - 0.7 * g / len(rows) for w, g in zip(weights, gradient)]
        return cls(weights)

    def predict(self, row):
        return int(sum(w * x for w, x in zip(self.weights, row.features())) >= 0)


def current_window(pool, rng):
    n_risky = round(WINDOW_SIZE * TARGET_SHARE)
    risky = rng.sample([row for row in pool if row.risky], n_risky)
    eligible = rng.sample([row for row in pool if not row.risky], WINDOW_SIZE - n_risky)
    current = [replace(row, age=row.age + AGE_SHIFT) for row in risky + eligible]
    rng.shuffle(current)
    return current


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def f1(rows):
    tp = sum(actual == predicted == 1 for actual, predicted in rows)
    return ratio(2 * tp, sum(actual + predicted for actual, predicted in rows))


def evaluate(model, rows):
    pairs = [(row, model.predict(row)) for row in rows]
    groups = {}
    for sex in sorted({row.sex for row in rows}):
        group = [(row, predicted) for row, predicted in pairs if row.sex == sex]
        eligible = sum(not row.risky for row, _ in group)
        groups[sex] = {
            "n": len(group),
            "eligible": eligible,
            "approval_rate": mean(1 - predicted for _, predicted in group),
            "tpr_eligible": ratio(
                sum(row.risky == predicted == 0 for row, predicted in group), eligible
            ),
        }
    female, male = groups["female"], groups["male"]
    return {
        "n": len(rows),
        "mean_age": mean(row.age for row in rows),
        "risky_share": mean(row.risky for row in rows),
        "f1": f1([(row.risky, predicted) for row, predicted in pairs]),
        "groups": groups,
        "approval_gap": female["approval_rate"] - male["approval_rate"],
        "tpr_gap": (
            female["tpr_eligible"] - male["tpr_eligible"]
            if female["tpr_eligible"] is not None and male["tpr_eligible"] is not None
            else None
        ),
    }


def psi(reference, current):
    keys = reference.keys() | current.keys()
    ref_size = reference.total() + 0.5 * len(keys)
    cur_size = current.total() + 0.5 * len(keys)
    result = 0.0
    for key in keys:
        p = (reference[key] + 0.5) / ref_size
        q = (current[key] + 0.5) / cur_size
        result += (q - p) * math.log(q / p)
    return result


def compare(reference, current):
    ref_age = Counter(row.age // 5 * 5 for row in reference)
    cur_age = Counter(row.age // 5 * 5 for row in current)
    return {
        "age_bins": [
            {"lower": age, "reference": ref_age[age], "current": cur_age[age]}
            for age in sorted(ref_age.keys() | cur_age.keys())
        ],
        "age_psi": psi(ref_age, cur_age),
        "target_psi": psi(
            Counter(row.risky for row in reference), Counter(row.risky for row in current)
        ),
    }


def run_experiment():
    rng = random.Random(42)
    model = LogisticModel.train(generate(rng, 5000))
    reference = generate(rng, WINDOW_SIZE)
    current = current_window(generate(rng, 4000), rng)
    result = {
        "reference": evaluate(model, reference),
        "current": evaluate(model, current),
        "drift": compare(reference, current),
    }
    return result, reference, current
