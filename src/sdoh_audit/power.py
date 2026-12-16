"""How many annotated notes does a subgroup audit need?

The synthetic generator plants a real insurance gap for the rules extractor (it
misses indirect wording, which is more common in Medicaid and self-pay notes).
This script repeats the audit on many independently generated gold sets of each
size and reports how often the gap is detected (flagged: above threshold with a
95% CI excluding zero). That detection rate is the audit's statistical power.

    python -m sdoh_audit.power --sizes 300 600 1000 2000 --reps 40

Use the answer to size a real annotation budget before spending annotator time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import synth
from .evaluate import subgroup_audit
from .extractors.rules import RulesExtractor
from .labels import LABELS


def detection_rate(size: int, reps: int, heldout_prob: float, n_boot: int, gap_threshold: float,
                   base_seed: int = 1000) -> dict:
    flags, gaps = [], []
    rules = RulesExtractor()
    for r in range(reps):
        notes = synth.generate(size, base_seed + r, heldout_prob=heldout_prob, prefix="P")
        gold = pd.DataFrame([{"note_id": n.note_id, "text": n.text, "sex": n.sex, "race": n.race,
                              "insurance": n.insurance, **n.labels} for n in notes])
        pred = rules.predict(gold)
        audit = subgroup_audit(gold, pred[["note_id", *LABELS]].set_index("note_id")
                               .loc[gold["note_id"]].reset_index(), gap_threshold=gap_threshold,
                               n_boot=n_boot, seed=base_seed + r)["insurance"]
        flags.append(audit["flag"])
        gaps.append(audit["f1_gap"])
    return {"size": size, "reps": reps, "detection_rate": float(np.mean(flags)),
            "median_gap": float(np.median(gaps))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[300, 600, 1000, 2000])
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--heldout-prob", type=float, default=0.25)
    ap.add_argument("--gap-threshold", type=float, default=0.05)
    ap.add_argument("--out", default="results/synthetic/power.json")
    args = ap.parse_args()
    rows = [detection_rate(s, args.reps, args.heldout_prob, args.n_boot, args.gap_threshold)
            for s in args.sizes]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))
    print("| Annotated notes | Detection rate (power) | Median insurance F1 gap |")
    print("|---|---|---|")
    for r in rows:
        print(f"| {r['size']} | {r['detection_rate']:.0%} | {r['median_gap']:.3f} |")


if __name__ == "__main__":
    main()
