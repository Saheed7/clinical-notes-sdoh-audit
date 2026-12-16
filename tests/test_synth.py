from sdoh_audit import synth
from sdoh_audit.labels import LABELS


def test_generation_is_deterministic():
    a = synth.generate(50, seed=3)
    b = synth.generate(50, seed=3)
    assert [n.text for n in a] == [n.text for n in b]
    assert [n.labels for n in a] == [n.labels for n in b]


def test_training_pool_never_uses_heldout_phrasing():
    pool = " ".join(n.text for n in synth.generate(800, seed=1, heldout_prob=0.0))
    for label in LABELS:
        for kind in ("explicit", "indirect"):
            bank = synth.POSITIVE[label][kind]
            k = max(1, len(bank) // 3)
            for phrase in bank[-k:]:
                fixed = phrase.split("{")[0].strip()  # text before any slot
                if len(fixed) > 12:
                    assert fixed not in pool, f"held-out phrase leaked into pool: {fixed}"


def test_planted_documentation_shift():
    notes = synth.generate(3000, seed=2)
    share_b = {ins: sum(n.style == "B" for n in notes if n.insurance == ins)
               / max(1, sum(n.insurance == ins for n in notes)) for ins in synth.INSURANCES}
    assert share_b["Medicaid"] > share_b["Private"] + 0.3


def test_simulated_annotators_mostly_agree():
    notes = synth.generate(200, seed=4)
    a = synth.simulate_annotator(notes, seed=1)
    b = synth.simulate_annotator(notes, seed=2)
    same = sum(a[n.note_id][lab] == b[n.note_id][lab] for n in notes for lab in LABELS)
    assert same / (len(notes) * len(LABELS)) > 0.95
