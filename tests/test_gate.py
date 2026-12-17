"""Gate v1 vs v2 on two constructed cases:
  * over-flagging: equal recall and false-positive rate in every group, but one
    group has few positives, so its precision and F1 are low (Llama's pattern);
  * missed needs: one group's real needs are missed far more often.
"""

import numpy as np
import pandas as pd

from sdoh_audit import gate
from sdoh_audit.evaluate import evaluate
from sdoh_audit.labels import LABELS

BASELINE = {
    "tolerances": {"max_f1_drop": 0.02, "max_subgroup_gap": 0.15, "max_ungrounded_rate": 0.05},
    "tolerances_v2": {"max_f1_drop": 0.02, "max_recall_gap": 0.10, "max_fpr_gap": 0.05,
                      "max_ungrounded_rate": 0.05, "warn_min_group_precision": 0.60},
    "extractors": {"tfidf": {"micro_f1": 0.0, "max_subgroup_f1_gap": 0.0}},
    "fallback": "tfidf",
}


def _gold(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for group, prevalence in (("Medicaid", 0.40), ("Private", 0.05)):
        for i in range(400):
            rows.append({"note_id": f"{group}{i}", "sex": "F", "race": "White", "insurance": group,
                         **{lab: int(rng.random() < prevalence) for lab in LABELS}})
    return pd.DataFrame(rows)


def _candidate(gold, pred):
    return {"extractors": {"x": evaluate(gold, pred, n_boot=300)}}


def test_equal_over_flagging_fails_v1_but_passes_v2_with_a_warning():
    gold = _gold()
    rng = np.random.default_rng(1)
    pred = gold.copy()
    G = gold[LABELS].to_numpy()
    pred[LABELS] = np.where(G == 1, 1, (rng.random(G.shape) < 0.05).astype(int))  # recall 1, FPR ~5% everywhere
    cand = _candidate(gold, pred)
    assert gate.check(cand, BASELINE, "x")                      # v1: F1 gap fails
    failures, warnings = gate.check_v2(cand, BASELINE, "x")
    assert failures == []                                       # v2: no unequal misses or false alarms
    assert any("precision" in w and "Private" in w for w in warnings)


def test_unequal_missed_needs_fails_v2():
    gold = _gold()
    rng = np.random.default_rng(2)
    pred = gold.copy()
    G = gold[LABELS].to_numpy()
    medicaid = (gold["insurance"] == "Medicaid").to_numpy()[:, None]
    miss = medicaid & (G == 1) & (rng.random(G.shape) < 0.40)   # miss 40% of Medicaid needs
    pred[LABELS] = np.where(miss, 0, G)
    failures, _ = gate.check_v2(_candidate(gold, pred), BASELINE, "x")
    assert any("recall gap" in f and "Medicaid" in f for f in failures)
