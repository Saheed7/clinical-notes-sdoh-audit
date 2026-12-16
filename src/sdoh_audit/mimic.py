"""MIMIC-IV-Note loader (credentialed PhysioNet data; runs only on your machine).

Expected layout, as downloaded from PhysioNet (paths are configurable):

    data/mimic/note/discharge.csv.gz      MIMIC-IV-Note (note_id, subject_id, hadm_id, text, ...)
    data/mimic/hosp/patients.csv.gz       MIMIC-IV (subject_id, gender, ...)
    data/mimic/hosp/admissions.csv.gz     MIMIC-IV (subject_id, hadm_id, insurance, race, ...)

Rules this module follows, from the PhysioNet credentialed data use agreement:
  * Data stays on this machine. Everything under data/ is git-ignored.
  * Notes are never sent to a third-party service. The LLM extractor refuses any
    non-local endpoint when the source is MIMIC (see llm.py).
  * Nothing written to results/ contains note text.

Sampling streams the large discharge file in chunks and keeps the notes with the
smallest salted hash of note_id, which gives a reproducible random sample without
loading all notes into memory.
"""

from __future__ import annotations

import hashlib
import heapq
from pathlib import Path

import pandas as pd


def _rank(note_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{note_id}".encode()).hexdigest()
    return int(digest[:16], 16)


def map_race(value) -> str:
    v = value.upper() if isinstance(value, str) else ""
    if v.startswith("WHITE"):
        return "White"
    if v.startswith("BLACK"):
        return "Black"
    if v.startswith("HISPANIC") or "LATINO" in v:
        return "Hispanic"
    if v.startswith("ASIAN"):
        return "Asian"
    return "Other"


def map_insurance(value) -> str:
    v = value.strip().lower() if isinstance(value, str) else ""
    if v == "medicare":
        return "Medicare"
    if v == "medicaid":
        return "Medicaid"
    if v in {"private"}:
        return "Private"
    if v in {"no charge", "self pay", "self-pay"}:
        return "Self-pay"
    return "Other"


def sample_discharge_notes(mimic_dir: str | Path, n: int, seed: int = 7,
                           chunksize: int = 20_000) -> pd.DataFrame:
    mimic_dir = Path(mimic_dir)
    note_path = mimic_dir / "note" / "discharge.csv.gz"
    heap: list[tuple[int, str, int, int, str]] = []  # (-rank, note_id, subject, hadm, text)
    for chunk in pd.read_csv(note_path, usecols=["note_id", "subject_id", "hadm_id", "text"],
                             chunksize=chunksize):
        for row in chunk.itertuples(index=False):
            item = (-_rank(str(row.note_id), seed), str(row.note_id), int(row.subject_id),
                    int(row.hadm_id), str(row.text))
            if len(heap) < n:
                heapq.heappush(heap, item)
            elif item[0] > heap[0][0]:
                heapq.heapreplace(heap, item)
    notes = pd.DataFrame(
        [(nid, sid, hid, text) for _, nid, sid, hid, text in heap],
        columns=["note_id", "subject_id", "hadm_id", "text"],
    )

    patients = pd.read_csv(mimic_dir / "hosp" / "patients.csv.gz", usecols=["subject_id", "gender"])
    admissions = pd.read_csv(mimic_dir / "hosp" / "admissions.csv.gz",
                             usecols=["hadm_id", "insurance", "race"])
    df = notes.merge(patients, on="subject_id", how="left").merge(admissions, on="hadm_id", how="left")
    df["sex"] = df["gender"].fillna("Unknown")
    df["race"] = df["race"].map(map_race)
    df["insurance"] = df["insurance"].map(map_insurance)
    df = df.sort_values("note_id").reset_index(drop=True)
    return df[["note_id", "subject_id", "hadm_id", "text", "sex", "race", "insurance"]]


def pick_for_annotation(df: pd.DataFrame, n: int, seed: int = 7) -> pd.DataFrame:
    """Stratify the annotation sample by insurance so small groups have enough
    notes for a subgroup audit (at least min(30, group size) per group)."""
    per_group = max(30, n // max(df["insurance"].nunique(), 1))
    parts = [g.sample(min(len(g), per_group), random_state=seed) for _, g in df.groupby("insurance")]
    picked = pd.concat(parts)
    if len(picked) > n:
        picked = picked.sample(n, random_state=seed)
    elif len(picked) < n:
        rest = df.drop(picked.index)
        picked = pd.concat([picked, rest.sample(min(len(rest), n - len(picked)), random_state=seed)])
    return picked.sort_values("note_id").reset_index(drop=True)
