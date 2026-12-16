"""Label schema for social determinants of health (SDoH) extraction.

Each label is a note-level binary decision about the PATIENT's CURRENT status.
Negated, historical (resolved), and family-member mentions are NOT positive.
The same definitions are used by the rules, the annotation protocol and the LLM
prompt, so every extractor is judged against one written standard.
"""

from __future__ import annotations

LABELS: list[str] = [
    "housing_instability",
    "food_insecurity",
    "transportation_barrier",
    "unemployment",
    "social_isolation",
    "substance_use",
]

DEFINITIONS: dict[str, str] = {
    "housing_instability": (
        "Patient is currently homeless, living in a shelter or vehicle, staying "
        "temporarily with others (couch surfing), facing eviction, or unable to "
        "pay rent."
    ),
    "food_insecurity": (
        "Patient currently lacks reliable access to enough food: skips meals for "
        "cost, runs out of food or benefits (e.g. SNAP), relies on food pantries."
    ),
    "transportation_barrier": (
        "Patient currently lacks transportation to appointments, pharmacy or "
        "work, or has missed care because of transportation."
    ),
    "unemployment": (
        "Patient is currently unemployed or recently lost a job and is not "
        "retired by choice. Retirement and disability benefits alone do not count."
    ),
    "social_isolation": (
        "Patient currently lives alone without support, has no caregiver or "
        "contacts, or reports loneliness or lack of social support."
    ),
    "substance_use": (
        "Patient currently smokes tobacco, misuses alcohol, or uses illicit "
        "drugs. Former use, remote history and family members' use do not count."
    ),
}


def empty_labels() -> dict[str, int]:
    return {label: 0 for label in LABELS}
