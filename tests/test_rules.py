import pytest

from sdoh_audit.extractors.rules import extract_one


@pytest.mark.parametrize("text,label", [
    ("Patient is currently homeless.", "housing_instability"),
    ("pt couch surfing w/ friends.", "housing_instability"),
    ("SNAP ran out mid month, pt skipping meals.", "food_insecurity"),
    ("Patient is a current smoker, 1 pack per day.", "substance_use"),
    ("Patient lives alone and has no social support.", "social_isolation"),
])
def test_positive_mentions(text, label):
    labels, evidence = extract_one(text)
    assert labels[label] == 1
    assert evidence[label]


@pytest.mark.parametrize("text,label", [
    ("Denies tobacco, alcohol or drug use.", "substance_use"),       # negated
    ("Never smoker. No alcohol use.", "substance_use"),               # negated
    ("Former smoker, quit 10 years ago.", "substance_use"),           # historical
    ("Was homeless in 2015, now in stable housing.", "housing_instability"),  # historical
    ("Father drinks heavily.", "substance_use"),                      # family member
    ("Brother is homeless.", "housing_instability"),                  # family member
    ("Smoke detector education provided.", "substance_use"),          # distractor
    ("Screened negative for food insecurity.", "food_insecurity"),    # negated
])
def test_non_positive_mentions(text, label):
    labels, _ = extract_one(text)
    assert labels[label] == 0
