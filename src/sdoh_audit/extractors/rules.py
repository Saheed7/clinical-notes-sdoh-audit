"""Rule-based baseline: a keyword lexicon per label plus NegEx-style context rules.

This is how many SDoH pipelines start, and it is the reference point every other
extractor must beat. The lexicon is written from the label definitions in
labels.py, so it covers the wording those definitions use and misses colloquial,
abbreviated or novel phrasing. That
weakness is what the subgroup audit is designed to expose.
"""

from __future__ import annotations

import re

import pandas as pd

from ..labels import LABELS

LEXICON: dict[str, list[str]] = {
    "housing_instability": [r"homeless", r"shelter", r"evict(ed|ion)", r"housing instability",
                            r"unstably housed", r"couch surfing", r"unable to pay rent",
                            r"behind on rent"],
    "food_insecurity": [r"food insecur(e|ity)", r"(not|n't) have enough food", r"pantry",
                        r"skip(s|ping)? meals", r"SNAP", r"food stamps"],
    "transportation_barrier": [r"transportation barriers?", r"lacks? transportation",
                               r"no transportation", r"no ride", r"missed (appointments|appts)"],
    "unemployment": [r"unemployed", r"lost (his|her|their) job", r"jobless", r"laid off"],
    "social_isolation": [r"lives alone", r"social isolation", r"(no|lack of) social support",
                         r"lonel(y|iness)", r"no caregiver"],
    "substance_use": [r"smoker", r"smokes", r"cigarettes?", r"tobacco", r"alcohol use", r"drinks",
                      r"cocaine", r"heroin", r"fentanyl", r"opioid use", r"ppd"],
}
NEGATION = re.compile(r"\b(denies|denied|no|not|never|negative for|without)\b", re.IGNORECASE)
HISTORICAL = re.compile(r"\b(former|formerly|quit|previously|was|resolved|remote history|"
                        r"in remission|sober)\b", re.IGNORECASE)
FAMILY = re.compile(r"\b(mother|father|brother|sister|daughter|son|husband|wife|cousin|"
                    r"parents?|family history)\b", re.IGNORECASE)
SENTENCE_SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+")
NEG_WINDOW_TOKENS = 6

COMPILED = {label: [re.compile(rf"\b{p}\b", re.IGNORECASE) for p in pats] for label, pats in LEXICON.items()}


def _is_positive_mention(sentence: str, match: re.Match) -> bool:
    before = sentence[: match.start()]
    window = " ".join(before.split()[-NEG_WINDOW_TOKENS:])
    if NEGATION.search(window):
        return False
    if HISTORICAL.search(sentence):
        return False
    return not FAMILY.search(before)


def extract_one(text: str) -> tuple[dict[str, int], dict[str, str]]:
    labels = {label: 0 for label in LABELS}
    evidence: dict[str, str] = {}
    for sentence in SENTENCE_SPLIT.split(text):
        for label, patterns in COMPILED.items():
            if labels[label]:
                continue
            for pattern in patterns:
                m = pattern.search(sentence)
                if m and _is_positive_mention(sentence, m):
                    labels[label] = 1
                    evidence[label] = sentence.strip()
                    break
    return labels, evidence


class RulesExtractor:
    name = "rules"

    def fit(self, train: pd.DataFrame | None = None) -> RulesExtractor:
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for note_id, text in zip(df["note_id"], df["text"]):
            labels, _ = extract_one(text)
            rows.append({"note_id": note_id, **labels})
        return pd.DataFrame(rows)
