import gzip
import json

import pandas as pd
import pytest

from sdoh_audit import annotate, gate, mimic
from sdoh_audit.experiment import load_config, run
from sdoh_audit.labels import LABELS


def test_agreement_and_adjudication():
    a = pd.DataFrame({"note_id": ["n1", "n2"], **{lab: [0, 1] for lab in LABELS}})
    b = a.copy()
    b.loc[0, "housing_instability"] = 1
    stats, dis = annotate.agreement(a, b)
    assert stats["n_disagreements"] == 1
    with pytest.raises(ValueError):
        annotate.adjudicate(a, dis)  # unresolved
    dis["final"] = 1
    gold = annotate.adjudicate(a, dis)
    assert gold.set_index("note_id").at["n1", "housing_instability"] == 1


def _write_gz(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        df.to_csv(f, index=False)


def test_mimic_loader_on_fake_files(tmp_path):
    notes = pd.DataFrame({"note_id": [f"1-DS-{i}" for i in range(10)], "subject_id": range(10),
                          "hadm_id": range(100, 110), "text": [f"note {i}" for i in range(10)]})
    _write_gz(tmp_path / "note" / "discharge.csv.gz", notes)
    _write_gz(tmp_path / "hosp" / "patients.csv.gz",
              pd.DataFrame({"subject_id": range(10), "gender": ["F", "M"] * 5}))
    _write_gz(tmp_path / "hosp" / "admissions.csv.gz",
              pd.DataFrame({"hadm_id": range(100, 110), "insurance": ["Medicaid", "Medicare"] * 5,
                            "race": ["BLACK/AFRICAN AMERICAN", "WHITE", "HISPANIC/LATINO - CUBAN",
                                     "ASIAN - CHINESE", "UNKNOWN"] * 2}))
    df = mimic.sample_discharge_notes(tmp_path, n=4, seed=1, chunksize=3)
    again = mimic.sample_discharge_notes(tmp_path, n=4, seed=1, chunksize=5)
    assert len(df) == 4 and df["note_id"].tolist() == again["note_id"].tolist()  # chunk-size invariant
    assert set(df["race"]) <= {"White", "Black", "Hispanic", "Asian", "Other"}


def test_end_to_end_synthetic_and_no_text_in_results():
    cfg = load_config("configs/default.yaml")
    cfg["synthetic"].update({"n_notes": 700, "n_annotated": 200})
    cfg["evaluation"]["n_boot"] = 100
    results = run(cfg, "synthetic", [])
    assert set(results["extractors"]) == {"rules", "tfidf"}
    assert results["extractors"]["tfidf"]["micro_f1"] > results["extractors"]["rules"]["micro_f1"]
    dumped = json.dumps(results, default=str)
    assert "couch surfing" not in dumped and "History of Present Illness" not in dumped


def test_gate_blocks_regressions():
    base = {"tolerances": {"max_f1_drop": 0.02, "max_subgroup_gap": 0.10, "max_ungrounded_rate": 0.05},
            "extractors": {"x": {"micro_f1": 0.85}}}
    good = {"extractors": {"x": {"micro_f1": 0.84, "max_subgroup_f1_gap": 0.05}}}
    worse = {"extractors": {"x": {"micro_f1": 0.80, "max_subgroup_f1_gap": 0.15,
                                  "llm": {"ungrounded_rate": 0.2}}}}
    assert gate.check(good, base, "x") == []
    assert len(gate.check(worse, base, "x")) == 3
    unscored = {"extractors": {"x": {"micro_f1": 0.9, "max_subgroup_f1_gap": 0.0,
                                     "subgroups": {"sex": {"best_group": None}}}}}
    assert any("did not run" in f for f in gate.check(unscored, base, "x"))


def test_mimic_path_uses_cross_validation(tmp_path):
    from sdoh_audit import synth

    notes = synth.generate(200, seed=11, heldout_prob=0.25)
    df = pd.DataFrame([{"note_id": n.note_id, "text": n.text, "sex": n.sex, "race": n.race,
                        "insurance": n.insurance, **n.labels} for n in notes])
    df.drop(columns=LABELS).to_csv(tmp_path / "sample.csv", index=False)
    df[["note_id", *LABELS]].to_csv(tmp_path / "gold.csv", index=False)
    cfg = load_config("configs/default.yaml")
    cfg["mimic"].update({"annotation_sample": str(tmp_path / "sample.csv"),
                         "gold": str(tmp_path / "gold.csv"), "agreement": str(tmp_path / "none.json")})
    cfg["evaluation"]["n_boot"] = 50
    results = run(cfg, "mimic", [])
    assert results["extractors"]["tfidf"]["n_notes"] == 200
