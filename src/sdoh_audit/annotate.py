"""Annotation workflow: export sheets, measure agreement, adjudicate to gold.

Real use (MIMIC, all files stay under data/, which is git-ignored):

    python -m sdoh_audit.annotate export --sample data/interim/annotation_sample.csv
    # two annotators fill data/annotation/annotator_A.csv and annotator_B.csv (0/1 per label)
    python -m sdoh_audit.annotate agreement
    # resolve each row of data/annotation/adjudication.csv (column final = 0/1)
    python -m sdoh_audit.annotate adjudicate

The protocol both annotators follow is docs/annotation_protocol.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluate import cohen_kappa
from .labels import LABELS

ANN_DIR = Path("data/annotation")


def export(sample_csv: str | Path, out_dir: Path = ANN_DIR) -> None:
    df = pd.read_csv(sample_csv)
    notes_dir = out_dir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    for note_id, text in zip(df["note_id"], df["text"]):
        (notes_dir / f"{note_id}.txt").write_text(str(text), encoding="utf-8")
    sheet = pd.DataFrame({"note_id": df["note_id"]})
    for lab in LABELS:
        sheet[lab] = ""
    sheet["comment"] = ""
    for who in ("A", "B"):
        sheet.to_csv(out_dir / f"annotator_{who}.csv", index=False)
    print(f"Exported {len(df)} notes to {notes_dir} and 2 blank sheets.")


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    a = a.set_index("note_id").sort_index()
    b = b.set_index("note_id").loc[a.index]
    per_label = {lab: cohen_kappa(a[lab].astype(int), b[lab].astype(int)) for lab in LABELS}
    pooled = cohen_kappa(a[LABELS].astype(int).to_numpy().ravel(),
                         b[LABELS].astype(int).to_numpy().ravel())
    rows = [{"note_id": nid, "label": lab, "A": int(a.at[nid, lab]), "B": int(b.at[nid, lab]),
             "final": ""}
            for nid in a.index for lab in LABELS if int(a.at[nid, lab]) != int(b.at[nid, lab])]
    return {"pooled_kappa": pooled, "per_label_kappa": per_label,
            "n_disagreements": len(rows)}, pd.DataFrame(rows)


def adjudicate(a: pd.DataFrame, adjudication: pd.DataFrame) -> pd.DataFrame:
    gold = a.set_index("note_id")[LABELS].astype(int).copy()
    for row in adjudication.itertuples(index=False):
        if str(row.final).strip() == "":
            raise ValueError(f"Unresolved disagreement: {row.note_id} / {row.label}")
        gold.at[row.note_id, row.label] = int(row.final)
    return gold.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--sample", required=True)
    sub.add_parser("agreement")
    sub.add_parser("adjudicate")
    args = ap.parse_args()

    if args.cmd == "export":
        export(args.sample)
    elif args.cmd == "agreement":
        a = pd.read_csv(ANN_DIR / "annotator_A.csv")
        b = pd.read_csv(ANN_DIR / "annotator_B.csv")
        stats, disagreements = agreement(a, b)
        disagreements.to_csv(ANN_DIR / "adjudication.csv", index=False)
        (ANN_DIR / "agreement.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))
    elif args.cmd == "adjudicate":
        a = pd.read_csv(ANN_DIR / "annotator_A.csv")
        adj = pd.read_csv(ANN_DIR / "adjudication.csv", dtype={"final": str}, keep_default_na=False)
        gold = adjudicate(a, adj)
        gold.to_csv(ANN_DIR / "gold.csv", index=False)
        print(f"Wrote {len(gold)} gold rows to {ANN_DIR / 'gold.csv'}")


if __name__ == "__main__":
    main()
