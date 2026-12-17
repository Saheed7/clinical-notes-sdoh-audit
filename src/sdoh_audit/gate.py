"""Release gate: block a candidate extractor that is less accurate or less fair
than the recorded baseline.

    python -m sdoh_audit.gate --candidate results/synthetic/metrics.json --extractor tfidf

Fails (exit 1) if, versus baselines/reference_metrics.json:
  * micro-F1 drops by more than `max_f1_drop`, or
  * the largest subgroup F1 gap exceeds `max_subgroup_gap`, or
  * for an LLM, the ungrounded-claim rate exceeds `max_ungrounded_rate`, or
  * no subgroup was large enough to score (an audit that measured nothing
    must not pass).
The tolerances are starting points; set real ones with clinical and equity
stakeholders before using this on anything that informs care.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def check(candidate: dict, baseline: dict, extractor: str) -> list[str]:
    tol = baseline["tolerances"]
    cand = candidate["extractors"][extractor]
    # An extractor with no recorded baseline (e.g. a new LLM) must match the
    # fallback baseline (TF-IDF): a new model has to earn its place.
    base = baseline["extractors"].get(extractor) or baseline["extractors"][baseline.get("fallback", "tfidf")]
    failures = []
    drop = base["micro_f1"] - cand["micro_f1"]
    if drop > tol["max_f1_drop"]:
        failures.append(f"micro-F1 fell {drop:.3f} (limit {tol['max_f1_drop']})")
    subgroups = cand.get("subgroups")
    if subgroups is not None and all(s.get("best_group") is None for s in subgroups.values()):
        failures.append("no subgroup was large enough to score: the fairness audit did not run")
    if cand["max_subgroup_f1_gap"] > tol["max_subgroup_gap"]:
        failures.append(f"subgroup F1 gap {cand['max_subgroup_f1_gap']:.3f} "
                        f"(limit {tol['max_subgroup_gap']})")
    llm = cand.get("llm")
    if llm and llm["ungrounded_rate"] > tol["max_ungrounded_rate"]:
        failures.append(f"ungrounded rate {llm['ungrounded_rate']:.3f} "
                        f"(limit {tol['max_ungrounded_rate']})")
    return failures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline", default="baselines/reference_metrics.json")
    ap.add_argument("--extractor", required=True)
    args = ap.parse_args()
    candidate = json.loads(Path(args.candidate).read_text())
    baseline = json.loads(Path(args.baseline).read_text())
    failures = check(candidate, baseline, args.extractor)
    if failures:
        print(f"GATE FAILED for {args.extractor}:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print(f"GATE PASSED for {args.extractor}")


if __name__ == "__main__":
    main()
