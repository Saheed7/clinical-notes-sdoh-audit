"""Metrics: per-label and micro/macro F1, bootstrap confidence intervals, subgroup
audit, and inter-annotator agreement.

Subgroup audit: for each attribute (sex, race, insurance), micro-F1 and recall
are computed per group. A group is scored only if it has at least `min_n` notes
and `min_pos` positive labels; smaller groups are reported as insufficient rather
than producing a noisy gap. The gap is the max minus min across scored groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .labels import LABELS

ATTRIBUTES = ["sex", "race", "insurance"]


def _counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, fn


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else float("nan")


def micro_f1(gold: np.ndarray, pred: np.ndarray) -> float:
    return _f1(*_counts(gold.ravel(), pred.ravel()))


def micro_recall(gold: np.ndarray, pred: np.ndarray) -> float:
    tp, _, fn = _counts(gold.ravel(), pred.ravel())
    return tp / (tp + fn) if (tp + fn) else float("nan")


def _recall(g: np.ndarray, p: np.ndarray) -> float:
    tp, _, fn = _counts(g.ravel(), p.ravel())
    return tp / (tp + fn) if (tp + fn) else float("nan")


def _fpr(g: np.ndarray, p: np.ndarray) -> float:
    _, fp, _ = _counts(g.ravel(), p.ravel())
    negatives = int((g.ravel() == 0).sum())
    return fp / negatives if negatives else float("nan")


def _paired_gap(values: np.ndarray, boot_idx: list, G: np.ndarray, P: np.ndarray, metric,
                high: str, low: str) -> tuple[float, float]:
    """95% bootstrap CI of metric(high group) minus metric(low group), with both
    groups taken from the same resampled notes."""
    diffs = []
    for idx in boot_idx:
        v = values[idx]
        a = metric(G[idx][v == high], P[idx][v == high])
        b = metric(G[idx][v == low], P[idx][v == low])
        if not (np.isnan(a) or np.isnan(b)):
            diffs.append(a - b)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(lo), float(hi)


def per_label(gold: pd.DataFrame, pred: pd.DataFrame) -> dict[str, dict[str, float]]:
    out = {}
    for lab in LABELS:
        tp, fp, fn = _counts(gold[lab].to_numpy(), pred[lab].to_numpy())
        out[lab] = {
            "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
            "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
            "f1": _f1(tp, fp, fn),
            "support": tp + fn,
        }
    return out


def bootstrap_ci(gold: np.ndarray, pred: np.ndarray, n_boot: int = 1000, seed: int = 7,
                 alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = gold.shape[0]
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        value = micro_f1(gold[idx], pred[idx])
        if not np.isnan(value):
            stats.append(value)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def subgroup_audit(gold: pd.DataFrame, pred: pd.DataFrame, min_n: int = 30, min_pos: int = 10,
                   gap_threshold: float = 0.05, n_boot: int = 1000, seed: int = 7) -> dict:
    """Per-group micro-F1, precision, recall and false-positive rate, with three
    gaps: F1 (gate v1), recall and false-positive rate (gate v2). Each gap is the
    best-scoring group minus the worst on that metric.
    Its 95% CI comes from a bootstrap over notes of that same best-minus-worst
    difference. An attribute is flagged only if the gap exceeds the threshold AND
    the CI excludes zero, so sampling noise in small groups is not reported as bias."""
    G_all, P_all = gold[LABELS].to_numpy(), pred[LABELS].to_numpy()
    rng = np.random.default_rng(seed)
    boot_idx = [rng.integers(0, len(gold), len(gold)) for _ in range(n_boot)]
    report: dict = {}
    for attr in ATTRIBUTES:
        values = gold[attr].to_numpy()
        groups, scored = {}, {}
        for value in sorted(pd.unique(values)):
            mask = values == value
            positives = int(G_all[mask].sum())
            entry = {"n": int(mask.sum()), "positives": positives}
            if mask.sum() >= min_n and positives >= min_pos:
                g, p = G_all[mask].ravel(), P_all[mask].ravel()
                tp, fp, fn = _counts(g, p)
                negatives = int((g == 0).sum())
                entry.update({
                    "micro_f1": micro_f1(g, p),
                    "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
                    "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
                    "false_positive_rate": fp / negatives if negatives else float("nan"),
                    "tp": tp, "fp": fp, "fn": fn,
                })
                scored[str(value)] = entry["micro_f1"]
            else:
                entry["status"] = "insufficient n"
            groups[str(value)] = entry
        result = {"groups": groups, "f1_gap": 0.0, "f1_gap_ci95": [0.0, 0.0],
                  "best_group": None, "worst_group": None, "flag": False,
                  "recall_gap": 0.0, "recall_gap_ci95": [0.0, 0.0], "recall_worst_group": None,
                  "fpr_gap": 0.0, "fpr_gap_ci95": [0.0, 0.0], "fpr_worst_group": None}
        if len(scored) > 1:
            best = max(scored, key=scored.get)
            worst = min(scored, key=scored.get)
            lo, hi = _paired_gap(values, boot_idx, G_all, P_all, micro_f1, best, worst)
            gap = scored[best] - scored[worst]
            result.update({"f1_gap": gap, "f1_gap_ci95": [lo, hi],
                           "best_group": best, "worst_group": worst,
                           "flag": bool(gap > gap_threshold and lo > 0)})

            # Equalized-odds view: missed needs (recall) and false alarms (FPR).
            rec = {k: groups[k]["recall"] for k in scored}
            r_hi, r_lo = max(rec, key=rec.get), min(rec, key=rec.get)
            fpr = {k: groups[k]["false_positive_rate"] for k in scored}
            f_hi, f_lo = max(fpr, key=fpr.get), min(fpr, key=fpr.get)
            result.update({
                "recall_gap": rec[r_hi] - rec[r_lo],
                "recall_gap_ci95": list(_paired_gap(values, boot_idx, G_all, P_all, _recall, r_hi, r_lo)),
                "recall_worst_group": r_lo,
                "fpr_gap": fpr[f_hi] - fpr[f_lo],
                "fpr_gap_ci95": list(_paired_gap(values, boot_idx, G_all, P_all, _fpr, f_hi, f_lo)),
                "fpr_worst_group": f_hi,
            })
        report[attr] = result
    return report


def evaluate(gold: pd.DataFrame, pred: pd.DataFrame, n_boot: int = 1000, seed: int = 7,
             min_n: int = 30, min_pos: int = 10, gap_threshold: float = 0.05) -> dict:
    """gold and pred must share note order. Returns a JSON-serialisable dict."""
    gold = gold.reset_index(drop=True)
    pred = pred.set_index("note_id").loc[gold["note_id"]].reset_index()
    G, P = gold[LABELS].to_numpy(), pred[LABELS].to_numpy()
    labels = per_label(gold, pred)
    f1s = [v["f1"] for v in labels.values() if not np.isnan(v["f1"])]
    sub = subgroup_audit(gold, pred, min_n, min_pos, gap_threshold, n_boot, seed)
    return {
        "n_notes": len(gold),
        "n_positive_labels": int(G.sum()),
        "micro_f1": micro_f1(G, P),
        "micro_f1_ci95": list(bootstrap_ci(G, P, n_boot, seed)),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "per_label": labels,
        "subgroups": sub,
        "max_subgroup_f1_gap": max(v["f1_gap"] for v in sub.values()),
    }


def paired_bootstrap(gold: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 1000,
                     seed: int = 7) -> dict:
    """Micro-F1 difference (a minus b) on the SAME resampled notes. Because both
    extractors are scored on identical notes, this test is far more sensitive than
    comparing two separate confidence intervals for overlap."""
    rng = np.random.default_rng(seed)
    n = gold.shape[0]
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a, b = micro_f1(gold[idx], pred_a[idx]), micro_f1(gold[idx], pred_b[idx])
        if not (np.isnan(a) or np.isnan(b)):
            diffs.append(a - b)
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    # two-sided bootstrap p-value: how often the sign of the difference flips
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"diff": micro_f1(gold, pred_a) - micro_f1(gold, pred_b),
            "ci95": [float(lo), float(hi)], "p_value": float(p)}


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
