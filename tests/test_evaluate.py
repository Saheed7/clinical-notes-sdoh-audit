import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from sdoh_audit.evaluate import cohen_kappa, evaluate, micro_f1, subgroup_audit
from sdoh_audit.labels import LABELS


def test_micro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 2, (100, 6))
    p = rng.integers(0, 2, (100, 6))
    assert abs(micro_f1(g, p) - f1_score(g, p, average="micro")) < 1e-12


def test_kappa_matches_sklearn():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, 500)
    b = np.where(rng.random(500) < 0.9, a, 1 - a)
    assert abs(cohen_kappa(a, b) - cohen_kappa_score(a, b)) < 1e-12


def _frame(n, group, positives_every=2):
    df = pd.DataFrame({"note_id": [f"{group}{i}" for i in range(n)], "sex": "F", "race": "White",
                       "insurance": group})
    for lab in LABELS:
        df[lab] = [(i % positives_every == 0) * 1 for i in range(n)]
    return df


def test_small_groups_are_not_scored():
    gold = pd.concat([_frame(100, "Medicare"), _frame(10, "Self-pay")], ignore_index=True)
    audit = subgroup_audit(gold, gold.copy(), n_boot=50)
    assert audit["insurance"]["groups"]["Self-pay"]["status"] == "insufficient n"
    assert audit["insurance"]["f1_gap"] == 0.0


def test_real_gap_is_flagged():
    a, b = _frame(150, "Medicaid"), _frame(150, "Private")
    gold = pd.concat([a, b], ignore_index=True)
    pred = gold.copy()
    pred.loc[pred["insurance"] == "Medicaid", LABELS] = 0  # extractor misses everything for one group
    audit = subgroup_audit(gold, pred, n_boot=200)["insurance"]
    assert audit["flag"]
    assert audit["worst_group"] == "Medicaid"


def test_evaluate_aligns_by_note_id():
    gold = _frame(60, "Medicare")
    pred = gold.sample(frac=1, random_state=0)  # shuffled but identical
    m = evaluate(gold, pred, n_boot=50)
    assert m["micro_f1"] == 1.0
