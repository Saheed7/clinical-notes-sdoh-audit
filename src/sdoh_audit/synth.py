"""Synthetic discharge notes with known SDoH labels and demographics.

Why synthetic: MIMIC-IV-Note requires PhysioNet credentialing and may never be
committed to Git or used in CI. This generator lets the whole pipeline run, be
tested and be gated in public, and plants a known bias mechanism so the audit has
something real to find.

The planted mechanism (documentation-style shift):
  * Notes come from two documentation styles. Style A writes SDoH in templated,
    explicit phrases ("Patient is homeless."). Style B writes them in indirect,
    abbreviated free text ("pt couch surfing w/ friends since Aug").
  * The share of style B notes depends on insurance (Medicaid and self-pay
    patients are more often seen in the style B setting), not on race or sex.
  * So an extractor that only knows explicit phrases loses recall on exactly the
    patients most likely to have SDoH needs: an equity gap produced by
    documentation, which a subgroup audit should detect.

All data is seeded and fully synthetic. No real patient text is used.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .labels import LABELS

SEXES = ["F", "M"]
RACES = ["White", "Black", "Hispanic", "Asian", "Other"]
RACE_WEIGHTS = [0.55, 0.20, 0.12, 0.07, 0.06]
INSURANCES = ["Medicare", "Medicaid", "Private", "Self-pay"]
INSURANCE_WEIGHTS = [0.40, 0.25, 0.28, 0.07]

# P(style B | insurance): the planted documentation shift.
STYLE_B_SHARE = {"Medicare": 0.35, "Medicaid": 0.70, "Private": 0.20, "Self-pay": 0.75}

# P(label present | insurance). Plausible orders of magnitude, not estimates.
PREVALENCE = {
    "housing_instability": {"Medicare": 0.05, "Medicaid": 0.20, "Private": 0.03, "Self-pay": 0.24},
    "food_insecurity": {"Medicare": 0.06, "Medicaid": 0.18, "Private": 0.03, "Self-pay": 0.20},
    "transportation_barrier": {"Medicare": 0.10, "Medicaid": 0.16, "Private": 0.04, "Self-pay": 0.18},
    "unemployment": {"Medicare": 0.03, "Medicaid": 0.22, "Private": 0.05, "Self-pay": 0.30},
    "social_isolation": {"Medicare": 0.20, "Medicaid": 0.14, "Private": 0.08, "Self-pay": 0.15},
    "substance_use": {"Medicare": 0.18, "Medicaid": 0.30, "Private": 0.14, "Self-pay": 0.32},
}

# Phrase banks. "explicit" = style A, "indirect" = style B. The last ~third of
# each bank is HELD OUT: training-pool notes never use it, gold notes use it half
# the time. Real deployment text is always more varied than training text; this
# makes the synthetic benchmark measure generalisation, not memorisation.
POSITIVE = {
    "housing_instability": {
        "explicit": [
            "Patient is currently homeless.",
            "Patient reports housing instability and is facing eviction.",
            "Patient lives in a homeless shelter.",
            "Patient is unhoused at this time.",
            "Patient lacks stable housing.",
            "Patient is undomiciled.",
        ],
        "indirect": [
            "pt couch surfing w/ friends since {month}.",
            "sleeping in his car most nights, lost apt in {month}.",
            "staying at a motel week to week, landlord changed the locks.",
            "no fixed address at this time, staying w/ {relative} temporarily.",
            "behind on rent x{n} months, got a notice to vacate.",
            "living in a tent by the river per EMS.",
            "bouncing between friends' places, nowhere to d/c to.",
            "SW consulted for placement, pt has nowhere to stay.",
            "homless per pt, stays at the mission some nights.",
        ],
    },
    "food_insecurity": {
        "explicit": [
            "Patient reports food insecurity.",
            "Patient states she often does not have enough food to eat.",
            "Patient screened positive for food insecurity.",
            "Patient is food-insecure.",
            "Patient reports limited access to food.",
        ],
        "indirect": [
            "SNAP ran out mid month, pt skipping meals.",
            "gets most meals from the church pantry, fridge often empty.",
            "pt rationing food to pay for meds.",
            "eats 1 meal/day d/t cost.",
            "kids eat first, pt often goes without.",
            "can't afford groceries this month, relying on soup kitchen.",
            "ran out of food stamps, eating whatever {relative} brings.",
        ],
    },
    "transportation_barrier": {
        "explicit": [
            "Patient lacks transportation to medical appointments.",
            "Patient reports transportation barriers to care.",
            "Patient has no reliable transportation.",
            "Patient has difficulty getting to appointments due to transportation.",
        ],
        "indirect": [
            "no ride to appts, missed last {n} f/u visits.",
            "bus route cut, can't get to pharmacy.",
            "car repossessed, relies on neighbor for rides when available.",
            "walks 2 miles to clinic, no car.",
            "missed dialysis x{n} b/c ride fell through.",
            "can't afford cab to f/u, asked about medicaid ride.",
            "lost license, no way to get to PT.",
        ],
    },
    "unemployment": {
        "explicit": [
            "Patient is currently unemployed.",
            "Patient lost his job and is unemployed.",
            "Patient is out of work.",
            "Patient is not currently employed.",
        ],
        "indirect": [
            "laid off from warehouse job in {month}, looking for work.",
            "out of work since plant closed.",
            "pt between jobs, no income currently.",
            "fired in {month}, applying for unemployment.",
            "used to drive trucks, no job now.",
            "hasn't worked since restaurant shut down, no paycheck.",
            "job ended in {month}, filing for UI benefits.",
        ],
    },
    "social_isolation": {
        "explicit": [
            "Patient lives alone and has no social support.",
            "Patient reports social isolation and loneliness.",
            "Patient has no caregiver at home.",
            "Patient reports a lack of social support.",
        ],
        "indirect": [
            "lives by himself, no family nearby, nobody checks on him.",
            "no emergency contact on file, states no one to call.",
            "widowed, kids out of state, rarely talks to anyone.",
            "only contact is home health aide 2x/wk.",
            "no one to help after d/c, estranged from family.",
            "says the TV is his only company.",
            "no friends locally, moved here alone in {month}.",
        ],
    },
    "substance_use": {
        "explicit": [
            "Patient is a current smoker, 1 pack per day.",
            "Patient reports daily heavy alcohol use.",
            "Patient reports current cocaine use.",
            "Patient currently uses tobacco daily.",
            "Patient endorses ongoing methamphetamine use.",
        ],
        "indirect": [
            "1 ppd, trying to cut down.",
            "drinks a 6 pack most nights, +withdrawal hx.",
            "uses fentanyl intermittently, last use {n} days PTA.",
            "smokes about half a pack daily.",
            "EtOH: 1/5 vodka daily.",
            "+IVDU, last used yesterday.",
            "vapes and chews, 10 yrs, still using.",
            "UDS + cocaine, pt confirms use this wk.",
        ],
    },
}
RELATIVES = ["cousin", "sister", "a friend", "his brother", "her aunt"]

# Mentions that must NOT be labelled positive.
NEGATED = {
    "housing_instability": ["Patient has stable housing.", "Denies housing concerns.", "Not homeless; lives in own apartment."],
    "food_insecurity": ["Denies food insecurity.", "No concerns about access to food.", "Screened negative for food insecurity."],
    "transportation_barrier": ["Drives himself to appointments.", "Denies transportation barriers."],
    "unemployment": ["Works full time as a teacher.", "Currently employed as an electrician.", "Retired postal worker."],
    "social_isolation": ["Lives with wife who is supportive.", "Has strong support from family.", "Does not live alone; daughter lives with her."],
    "substance_use": ["Denies tobacco, alcohol or drug use.", "Never smoker. No alcohol use.", "Social drinker, 1-2 glasses of wine per month."],
}
HISTORICAL = {
    "housing_instability": ["Was homeless in 2015, now in stable housing."],
    "food_insecurity": ["Food insecurity resolved after enrolling in benefits last year."],
    "transportation_barrier": ["Previously had trouble getting rides; now has a car."],
    "unemployment": ["Was unemployed last year, now employed."],
    "social_isolation": ["Was isolated after divorce; now lives with partner."],
    "substance_use": ["Former smoker, quit 10 years ago.", "Remote history of alcohol use, sober 8 years."],
}
FAMILY = {
    "housing_instability": ["Brother is homeless."],
    "food_insecurity": ["Daughter's family uses the food bank."],
    "transportation_barrier": ["Mother has no car."],
    "unemployment": ["Husband is unemployed."],
    "social_isolation": ["Mother lives alone."],
    "substance_use": ["Father drinks heavily.", "Family history of alcohol use disorder."],
}
DISTRACTORS = [
    "Food allergy: shellfish.",
    "Device housing inspected, no cracks.",
    "Patient transported to radiology by wheelchair.",
    "Smoke detector education provided.",
    "Alcohol swab applied prior to injection.",
]
CLINICAL = {
    "hpi": [
        "Presented with 3 days of worsening dyspnea and productive cough.",
        "Admitted for chest pain; troponins negative x2.",
        "Presented with fever and dysuria, found to have pyelonephritis.",
        "Admitted with hyperglycemia, A1c 11.2.",
        "Presented after a mechanical fall with left hip pain.",
    ],
    "pmh": [
        "HTN, HLD, T2DM.",
        "COPD, CHF with reduced EF.",
        "CKD stage 3, gout.",
        "Asthma, depression.",
        "Atrial fibrillation on apixaban.",
    ],
    "course": [
        "Treated with IV antibiotics and transitioned to oral therapy.",
        "Diuresed with IV furosemide with improvement in symptoms.",
        "Insulin regimen adjusted; glucose improved.",
        "Seen by PT, cleared for discharge home with walker.",
        "Stress test negative; discharged on aspirin and statin.",
    ],
    "instructions": [
        "Follow up with PCP in 1 week.",
        "Return for chest pain, shortness of breath or fever.",
        "Take all medications as prescribed.",
    ],
}
MONTHS = ["January", "March", "May", "August", "October"]


@dataclass
class Note:
    note_id: str
    text: str
    sex: str
    race: str
    insurance: str
    style: str
    labels: dict[str, int] = field(default_factory=dict)


def _pick(rng: random.Random, bank: list[str], heldout_prob: float) -> str:
    k = max(1, len(bank) // 3)
    seen, unseen = bank[:-k], bank[-k:]
    phrase = rng.choice(unseen if rng.random() < heldout_prob else seen)
    return phrase.format(month=rng.choice(MONTHS), relative=rng.choice(RELATIVES),
                         n=rng.randint(2, 4))


def _social_history(rng: random.Random, labels: dict[str, int], style: str,
                    heldout_prob: float) -> list[str]:
    sentences: list[str] = []
    for label in LABELS:
        if labels[label]:
            # Real notes mix registers: 15% of mentions use the other style's wording.
            kind = "explicit" if style == "A" else "indirect"
            if rng.random() < 0.15:
                kind = "indirect" if kind == "explicit" else "explicit"
            sentences.append(_pick(rng, POSITIVE[label][kind], heldout_prob))
        else:
            roll = rng.random()
            if roll < 0.30:
                sentences.append(rng.choice(NEGATED[label]))
            elif roll < 0.38:
                sentences.append(rng.choice(HISTORICAL[label]))
            elif roll < 0.44:
                sentences.append(rng.choice(FAMILY[label]))
    rng.shuffle(sentences)
    return sentences


def make_note(rng: random.Random, idx: int, heldout_prob: float = 0.0, prefix: str = "SYN") -> Note:
    sex = rng.choice(SEXES)
    race = rng.choices(RACES, RACE_WEIGHTS)[0]
    insurance = rng.choices(INSURANCES, INSURANCE_WEIGHTS)[0]
    style = "B" if rng.random() < STYLE_B_SHARE[insurance] else "A"
    labels = {lab: int(rng.random() < PREVALENCE[lab][insurance]) for lab in LABELS}

    social = _social_history(rng, labels, style, heldout_prob)
    # In style B, some SDoH mentions drift out of Social History into the course.
    course = [rng.choice(CLINICAL["course"])]
    if style == "B" and len(social) > 1 and rng.random() < 0.5:
        course.append(social.pop())
    if rng.random() < 0.4:
        course.append(rng.choice(DISTRACTORS))

    header = "Social History:" if style == "A" else "SH:"
    text = "\n".join(
        [
            f"Sex: {sex}",
            "History of Present Illness:",
            rng.choice(CLINICAL["hpi"]),
            "Past Medical History:",
            rng.choice(CLINICAL["pmh"]),
            header,
            " ".join(social) if social else "Noncontributory.",
            "Hospital Course:",
            " ".join(course),
            "Discharge Instructions:",
            rng.choice(CLINICAL["instructions"]),
        ]
    )
    return Note(f"{prefix}-{idx:05d}", text, sex, race, insurance, style, labels)


def generate(n: int, seed: int = 7, heldout_prob: float = 0.0, prefix: str = "SYN") -> list[Note]:
    """heldout_prob=0 for training-pool notes; 0.5 for the gold test set."""
    rng = random.Random(seed)
    return [make_note(rng, i, heldout_prob, prefix) for i in range(n)]


def simulate_annotator(notes: list[Note], seed: int, flip_rate: float = 0.01,
                       indirect_miss_rate: float = 0.06) -> dict[str, dict[str, int]]:
    """Simulate one human annotator: small random flips, and occasional misses on
    indirect (style B) mentions. Used to exercise the agreement and adjudication
    tools exactly as they will be used on real annotations."""
    rng = random.Random(seed)
    out: dict[str, dict[str, int]] = {}
    for note in notes:
        row = {}
        for label in LABELS:
            value = note.labels[label]
            if value and note.style == "B" and rng.random() < indirect_miss_rate:
                value = 0
            elif rng.random() < flip_rate:
                value = 1 - value
            row[label] = value
        out[note.note_id] = row
    return out
