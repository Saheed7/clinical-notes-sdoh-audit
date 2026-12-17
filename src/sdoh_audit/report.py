"""Render metrics.json as a short Markdown report (no note text, ever)."""

from __future__ import annotations

from pathlib import Path

from .labels import LABELS


def _f(x, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def write_report(results: dict, path: Path) -> None:
    ex = results["extractors"]
    first = next(iter(ex.values()))
    lines = [f"# Results: {results['source']} data (seed {results['seed']})", ""]
    lines.append(f"Gold set: {first['n_notes']} notes, {first['n_positive_labels']} positive labels.")
    agr = results.get("agreement") or {}
    if agr:
        lines.append(f"Inter-annotator agreement before adjudication: pooled Cohen's kappa "
                     f"{_f(agr.get('pooled_kappa'))}, {agr.get('n_disagreements')} disagreements "
                     "resolved.")
    lines += ["", "## Overall", "",
              "| Extractor | Micro-F1 (95% CI) | Macro-F1 | Max subgroup F1 gap | Flagged attributes |",
              "|---|---|---|---|---|"]
    for name, m in ex.items():
        lo, hi = m["micro_f1_ci95"]
        scored = any(s["best_group"] is not None for s in m["subgroups"].values())
        flagged = ", ".join(a for a, s in m["subgroups"].items() if s["flag"]) or "none"
        gap = _f(m["max_subgroup_f1_gap"]) if scored else "not scored"
        if not scored:
            flagged = "n/a (groups too small)"
        lines.append(f"| {name} | {_f(m['micro_f1'])} ({_f(lo)} to {_f(hi)}) | {_f(m['macro_f1'])} "
                     f"| {gap} | {flagged} |")

    for attr in ("insurance", "race", "sex"):
        groups = list(first["subgroups"][attr]["groups"].keys())
        lines += ["", f"## Micro-F1 by {attr}", "",
                  "| Extractor | " + " | ".join(groups) + " | Gap (95% CI) |",
                  "|---|" + "---|" * (len(groups) + 1)]
        for name, m in ex.items():
            cells = []
            for g in groups:
                entry = m["subgroups"][attr]["groups"][g]
                cells.append(_f(entry.get("micro_f1")) if "micro_f1" in entry
                             else f"n={entry['n']}, too few")
            sa = m["subgroups"][attr]
            if sa["best_group"] is None:  # fewer than 2 groups large enough to score
                gap_cell = "not scored"
            else:
                lo, hi = sa["f1_gap_ci95"]
                mark = " (flagged)" if sa["flag"] else ""
                gap_cell = f"{_f(sa['f1_gap'])} ({_f(lo)} to {_f(hi)}){mark}"
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {gap_cell} |")

    comps = results.get("comparisons_vs_tfidf") or {}
    if comps:
        lines += ["", "## Paired comparison against TF-IDF (same notes resampled)", "",
                  "| Extractor | Micro-F1 difference | 95% CI | p-value |", "|---|---|---|---|"]
        for name, c in comps.items():
            lo, hi = c["ci95"]
            lines.append(f"| {name} | {c['diff']:+.3f} | {lo:+.3f} to {hi:+.3f} | {c['p_value']:.3f} |")

    lines += ["", "## Error profile by insurance (why a gap exists)", "",
              ("A gap driven by low recall means missed needs; one driven by low precision "
               "or a high false-positive rate means over-flagging."), "",
              "| Extractor | Group | Positive labels in gold | Precision | Recall | False-positive rate |",
              "|---|---|---|---|---|---|"]
    for name, m in ex.items():
        for g, entry in m["subgroups"]["insurance"]["groups"].items():
            if "precision" in entry:
                lines.append(f"| {name} | {g} | {entry['positives']} | {_f(entry['precision'])} | "
                             f"{_f(entry['recall'])} | {_f(entry['false_positive_rate'])} |")

    lines += ["", "## Equalized-odds gaps (gate v2)", "",
              ("Recall gap = unequal missed needs; false-positive-rate gap = unequal false "
               "alarms. Each is the highest group minus the lowest, with a paired bootstrap CI."), "",
              "| Extractor | Attribute | Recall gap (95% CI) | Most missed | FPR gap (95% CI) | Most false alarms |",
              "|---|---|---|---|---|---|"]
    for name, m in ex.items():
        for attr, sa in m["subgroups"].items():
            if sa["best_group"] is None:
                lines.append(f"| {name} | {attr} | not scored | | not scored | |")
                continue
            rlo, rhi = sa["recall_gap_ci95"]
            flo, fhi = sa["fpr_gap_ci95"]
            most_missed = sa["recall_worst_group"] if sa["recall_gap"] > 0 else "none (tie)"
            most_fa = sa["fpr_worst_group"] if sa["fpr_gap"] > 0 else "none (tie)"
            lines.append(f"| {name} | {attr} | {_f(sa['recall_gap'])} ({_f(rlo)} to {_f(rhi)}) | "
                         f"{most_missed} | {_f(sa['fpr_gap'])} ({_f(flo)} to {_f(fhi)}) | {most_fa} |")

    lines += ["", "## F1 by label", "", "| Extractor | " + " | ".join(LABELS) + " |",
              "|---|" + "---|" * len(LABELS)]
    for name, m in ex.items():
        lines.append(f"| {name} | " + " | ".join(_f(m["per_label"][l]["f1"]) for l in LABELS) + " |")

    if any("by_documentation_style" in m for m in ex.values()):
        lines += ["", "## Mechanism check (synthetic only): micro-F1 by documentation style", "",
                  "| Extractor | Style A (explicit) | Style B (indirect) |", "|---|---|---|"]
        for name, m in ex.items():
            s = m.get("by_documentation_style", {})
            lines.append(f"| {name} | {_f(s.get('A'))} | {_f(s.get('B'))} |")

    llm = {n: m["llm"] for n, m in ex.items() if "llm" in m}
    if llm:
        lines += ["", "## LLM grounding", "",
                  "| Model | Positive claims | Ungrounded (dropped) | Ungrounded rate | Parse errors |",
                  "|---|---|---|---|---|"]
        for n, s in llm.items():
            lines.append(f"| {n} | {s['positive_claims']} | {s['ungrounded_dropped']} | "
                         f"{_f(s['ungrounded_rate'])} | {s['parse_errors']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
