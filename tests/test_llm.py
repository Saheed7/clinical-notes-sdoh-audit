import json

import pandas as pd
import pytest

from sdoh_audit.extractors.llm import DataUseViolation, LLMExtractor, assert_local_endpoint, is_grounded
from sdoh_audit.labels import LABELS

NOTE = "SH: pt couch surfing w/ friends since May. Denies tobacco use."


def fake_transport(answer: dict, counter: list):
    def transport(url, payload):
        counter.append(payload)
        assert payload["format"]["required"] == LABELS          # schema enforced
        assert payload["options"]["temperature"] == 0
        return {"message": {"content": json.dumps(answer)}}
    return transport


def base_answer():
    return {lab: {"present": False, "evidence": ""} for lab in LABELS}


def test_grounded_positive_is_kept(tmp_path):
    ans = base_answer()
    ans["housing_instability"] = {"present": True, "evidence": "couch surfing w/ friends"}
    calls = []
    ext = LLMExtractor(cache_dir=tmp_path, transport=fake_transport(ans, calls))
    out = ext.predict(pd.DataFrame({"note_id": ["n1"], "text": [NOTE]}))
    assert out.loc[0, "housing_instability"] == 1
    assert ext.stats["ungrounded_dropped"] == 0


def test_ungrounded_positive_is_dropped(tmp_path):
    ans = base_answer()
    ans["food_insecurity"] = {"present": True, "evidence": "patient cannot afford food"}  # not in note
    ext = LLMExtractor(cache_dir=tmp_path, transport=fake_transport(ans, []))
    out = ext.predict(pd.DataFrame({"note_id": ["n1"], "text": [NOTE]}))
    assert out.loc[0, "food_insecurity"] == 0
    assert ext.stats["ungrounded_dropped"] == 1


def test_cache_prevents_second_call(tmp_path):
    calls = []
    df = pd.DataFrame({"note_id": ["n1"], "text": [NOTE]})
    LLMExtractor(cache_dir=tmp_path, transport=fake_transport(base_answer(), calls)).predict(df)
    second = LLMExtractor(cache_dir=tmp_path, transport=fake_transport(base_answer(), calls))
    second.predict(df)
    assert len(calls) == 1
    assert second.stats["cache_hits"] == 1


def test_malformed_output_counts_parse_error(tmp_path):
    def bad(url, payload):
        return {"message": {"content": "not json"}}
    ext = LLMExtractor(cache_dir=tmp_path, transport=bad)
    out = ext.predict(pd.DataFrame({"note_id": ["n1"], "text": [NOTE]}))
    assert out[LABELS].sum().sum() == 0
    assert ext.stats["parse_errors"] == 2  # one retry


def test_mimic_data_cannot_leave_the_machine():
    with pytest.raises(DataUseViolation):
        assert_local_endpoint("https://api.example.com/v1/chat", source="mimic")
    with pytest.raises(DataUseViolation):
        LLMExtractor(base_url="http://10.0.0.5:11434", source="mimic")
    assert_local_endpoint("http://localhost:11434/api/chat", source="mimic")


def test_is_grounded_normalises_whitespace_and_case():
    assert is_grounded("Couch  surfing", NOTE)
    assert not is_grounded("ab", NOTE)
