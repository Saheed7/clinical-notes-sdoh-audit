"""Release gate: block a candidate extractor that is less accurate or less fair
than the recorded baseline.

    python -m sdoh_audit.gate --candidate results/synthetic/metrics.json --extractor tfidf
    python -m sdoh_audit.gate --candidate ... --extractor llm:llama3.1:8b --version v1

Both versions fail (exit 1) if micro-F1 falls more than `max_f1_drop` below the
baseline, if an LLM's ungrounded-claim rate exceeds `max_ungrounded_rate`, or if
no subgroup was large enough to score (an audit that measured nothing must not
pass).

v1 (set before any LLM ran) also fails on a subgroup micro-F1 gap above
`max_subgroup_gap`. It is kept so its original results can be reproduced.

v2 (the default; see docs/gate_v2.md) replaces the F1 gap with equalized-odds
checks, because an F1 gap mixes missed needs with false alarms and penalises
groups with few positives:
  * fail if any attribute's RECALL gap (missed needs) exceeds `max_recall_gap`
    and its 95% CI excludes zero;
  * fail if any attribute's FALSE-POSITIVE-RATE gap exceeds `max_fpr_gap` and
    its 95% CI excludes zero;
  * warn, without failing, when a gap exceeds its limit but is not significant
    (the gold set may be too small to tell), and when any scored group's
    precision is below `warn_min_group_precision` (reviewer burden).

Tolerances are starting points; set real ones with clinical and equity
stakeholders before using this on anything that informs care.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _common(cand: dict, base: dict, tol: dict) -> list[str]:
    failures = []
    drop = base["micro_f1"] - cand["micro_f1"]
    if drop > tol["max_f1_drop"]:
        failures.append(f"micro-F1 fell {drop:.3f} below the baseline (limit {tol['max_f1_drop']})")
    subgroups = cand.get("subgroups")
    if subgroups is not None and all(s.get("best_group") is None for s in subgroups.values()):
        failures.append("no subgroup was large enough to score: the fairness audit did not run")
    llm = cand.get("llm")
    if llm and llm["ungrounded_rate"] > tol["max_ungrounded_rate"]:
        failures.append(f"ungrounded rate {llm['ungrounded_rate']:.3f} "
                        f"(limit {tol['max_ungrounded_rate']})")
    return failures


def _resolve(candidate: dict, baseline: dict, extractor: str) -> tuple[dict, dict]:
    cand = candidate["extractors"][extractor]
    # An extractor with no recorded baseline (e.g. a new LLM) must match the
    # fallback baseline (TF-IDF): a new model has to earn its place.
    base = baseline["extractors"].get(extractor) or baseline["extractors"][baseline.get("fallback", "tfidf")]
    return cand, base


def check(candidate: dict, baseline: dict, extractor: str) -> list[str]:
    """Gate v1: returns failures."""
    cand, base = _resolve(candidate, baseline, extractor)
    tol = baseline["tolerances"]
    failures = _common(cand, base, tol)
    if cand["max_subgroup_f1_gap"] > tol["max_subgroup_gap"]:
        failures.append(f"subgroup F1 gap {cand['max_subgroup_f1_gap']:.3f} "
                        f"(limit {tol['max_subgroup_gap']})")
    return failures


def check_v2(candidate: dict, baseline: dict, extractor: str) -> tuple[list[str], list[str]]:
    """Gate v2: returns (failures, warnings)."""
    cand, base = _resolve(candidate, baseline, extractor)
    tol = baseline["tolerances_v2"]
    failures = _common(cand, base, tol)
    warnings: list[str] = []
    for attr, s in (cand.get("subgroups") or {}).items():
        if s.get("best_group") is None:
            continue
        for key, limit_key, what in (("recall_gap", "max_recall_gap", "missed needs"),
                                     ("fpr_gap", "max_fpr_gap", "false alarms")):
            gap, (lo, hi) = s[key], s[f"{key}_ci95"]
            if gap <= tol[limit_key]:
                continue
            worst = s["recall_worst_group" if key == "recall_gap" else "fpr_worst_group"]
            msg = (f"{attr}: {key.replace('_', ' ')} {gap:.3f} (95% CI {lo:.3f} to {hi:.3f}, "
                   f"limit {tol[limit_key]}), more {what} for {worst}")
            if lo > 0:
                failures.append(msg)
            else:
                warnings.append(msg + "; not significant at this sample size, annotate more notes")
        for group, entry in s["groups"].items():
            precision = entry.get("precision")
            if precision is not None and precision < tol["warn_min_group_precision"]:
                warnings.append(f"{attr}={group}: precision {precision:.3f} "
                                f"(below {tol['warn_min_group_precision']}): about "
                                f"{1 - precision:.0%} of flags in this group would be false alarms")
    return failures, warnings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline", default="baselines/reference_metrics.json")
    ap.add_argument("--extractor", required=True)
    ap.add_argument("--version", choices=["v1", "v2"], default="v2")
    args = ap.parse_args()
    candidate = json.loads(Path(args.candidate).read_text())
    baseline = json.loads(Path(args.baseline).read_text())
    if args.version == "v1":
        failures, warnings = check(candidate, baseline, args.extractor), []
    else:
        failures, warnings = check_v2(candidate, baseline, args.extractor)
    label = f"{args.extractor} (gate {args.version})"
    for w in warnings:
        print(f"WARNING {w}")
    if failures:
        print(f"GATE FAILED for {label}:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print(f"GATE PASSED for {label}")


if __name__ == "__main__":
    main()
