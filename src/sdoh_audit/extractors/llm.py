"""LLM extractor: a local open-weight model via Ollama, with structured output and
evidence grounding.

Design choices:
  * Local only. With MIMIC data the endpoint must be localhost: the PhysioNet data
    use agreement forbids sending credentialed data to third-party services.
    `assert_local_endpoint` enforces this before any request is made.
  * Structured output. Ollama's `format` field takes a JSON schema, so the model
    must return {label: {present, evidence}} for every label.
  * Grounding. A positive label survives only if its evidence is a verbatim quote
    found in the note. Ungrounded positives are dropped and counted, so the audit
    reports how often the model asserted something it could not point to.
  * Determinism and caching. Temperature 0 and a fixed seed; every response is
    cached on disk (under data/, never committed) keyed by model, prompt version
    and note hash, so reruns are free and reproducible.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from ..labels import DEFINITIONS, LABELS

PROMPT_VERSION = "v1"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

Transport = Callable[[str, dict], dict]


class DataUseViolation(RuntimeError):
    """Raised when credentialed data would leave the local machine."""


def assert_local_endpoint(url: str, source: str) -> None:
    host = urlparse(url).hostname or ""
    if source == "mimic" and host not in LOCAL_HOSTS:
        raise DataUseViolation(
            f"Refusing to send MIMIC notes to '{host}'. Credentialed PhysioNet data "
            "may only be processed by a model running on this machine."
        )


def response_schema() -> dict:
    item = {
        "type": "object",
        "properties": {"present": {"type": "boolean"}, "evidence": {"type": "string"}},
        "required": ["present", "evidence"],
    }
    return {"type": "object", "properties": {lab: item for lab in LABELS}, "required": LABELS}


def system_prompt() -> str:
    defs = "\n".join(f"- {lab}: {DEFINITIONS[lab]}" for lab in LABELS)
    return (
        "You extract social determinants of health from a hospital discharge note.\n"
        "Decide each label about the PATIENT's CURRENT status only.\n"
        "Not positive: negated mentions, past or resolved problems, and problems of "
        "family members or other people.\n"
        "For each label return present (true/false) and evidence: a short phrase copied "
        "exactly, character for character, from the note. Use an empty string when "
        "present is false. Never paraphrase the evidence.\n\n"
        f"Labels:\n{defs}"
    )


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def is_grounded(evidence: str, text: str) -> bool:
    ev = _normalize(evidence)
    return len(ev) >= 3 and ev in _normalize(text)


def ollama_transport(url: str, payload: dict) -> dict:
    import requests

    resp = requests.post(url, json=payload, timeout=300)
    resp.raise_for_status()
    return resp.json()


class LLMExtractor:
    def __init__(self, model: str = "llama3.1:8b", base_url: str = "http://localhost:11434",
                 source: str = "synthetic", cache_dir: str | Path = "data/cache",
                 max_chars: int = 12_000, seed: int = 7, transport: Transport | None = None):
        self.model = model
        self.url = base_url.rstrip("/") + "/api/chat"
        self.source = source
        self.max_chars = max_chars
        self.seed = seed
        self.transport = transport or ollama_transport
        safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", model)
        self.cache_path = Path(cache_dir) / f"llm_{safe_model}_{PROMPT_VERSION}.jsonl"
        self.name = f"llm:{model}"
        self.stats = {"calls": 0, "cache_hits": 0, "parse_errors": 0,
                      "positive_claims": 0, "ungrounded_dropped": 0}
        assert_local_endpoint(self.url, source)

    def fit(self, train: pd.DataFrame | None = None) -> LLMExtractor:
        return self

    # cache ---------------------------------------------------------------
    def _key(self, text: str) -> str:
        h = hashlib.sha256(text.encode()).hexdigest()
        return f"{self.model}|{PROMPT_VERSION}|{self.seed}|{h}"

    def _load_cache(self) -> dict[str, dict]:
        cache: dict[str, dict] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                cache[rec["key"]] = rec["output"]
        return cache

    def _append_cache(self, key: str, output: dict) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "output": output}) + "\n")

    # model call ------------------------------------------------------------
    def _call(self, text: str) -> dict:
        payload = {
            "model": self.model,
            "stream": False,
            "format": response_schema(),
            "options": {"temperature": 0, "seed": self.seed, "num_ctx": 8192},
            "messages": [
                {"role": "system", "content": system_prompt()},
                {"role": "user", "content": text[: self.max_chars]},
            ],
        }
        for _attempt in range(2):
            self.stats["calls"] += 1
            raw = self.transport(self.url, payload)
            try:
                parsed = json.loads(raw["message"]["content"])
                return {lab: {"present": bool(parsed[lab]["present"]),
                              "evidence": str(parsed[lab].get("evidence", ""))} for lab in LABELS}
            except (KeyError, TypeError, json.JSONDecodeError):
                self.stats["parse_errors"] += 1
        return {lab: {"present": False, "evidence": ""} for lab in LABELS}

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        cache = self._load_cache()
        rows = []
        for note_id, text in zip(df["note_id"], df["text"]):
            key = self._key(text)
            if key in cache:
                self.stats["cache_hits"] += 1
                output = cache[key]
            else:
                output = self._call(text)
                self._append_cache(key, output)
                cache[key] = output
            row = {"note_id": note_id}
            for lab in LABELS:
                present = output[lab]["present"]
                if present:
                    self.stats["positive_claims"] += 1
                    if not is_grounded(output[lab]["evidence"], text):
                        self.stats["ungrounded_dropped"] += 1
                        present = False
                row[lab] = int(present)
            rows.append(row)
        return pd.DataFrame(rows)
