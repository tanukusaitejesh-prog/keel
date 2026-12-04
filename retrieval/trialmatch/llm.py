"""LLM query extraction: turn a long patient note into a short enrolment-focused query."""
from __future__ import annotations

import json
import os
import time

import requests

from .data import DATA

URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-20b"
PROMPT = """You prepare search queries for clinical-trial matching.
Read the patient note and return JSON with keys:
  "age": number or null, "sex": "male" | "female" | null,
  "conditions": list of the patient's diagnoses that a trial could enrol on, main problem first (max 6),
  "query": one line combining the main condition with the most relevant other conditions.
Use only facts in the note. Return JSON only."""


def extract(notes: dict[str, str], year: int) -> dict[str, dict]:
    path = DATA / "cache" / f"llm_queries_{year}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(path.read_text()) if path.exists() else {}
    key = os.environ["GROQ_API_KEY"]
    for q, note in notes.items():
        if q in cache:
            continue
        for attempt in range(6):
            t0 = time.perf_counter()
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, timeout=120, json={
                "model": MODEL, "temperature": 0, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": note}]})
            if r.status_code in (429, 500, 502, 503):
                time.sleep(float(r.headers.get("retry-after", 20)))
                continue
            r.raise_for_status()
            j = r.json()
            try:
                out = json.loads(j["choices"][0]["message"]["content"])
            except (json.JSONDecodeError, KeyError):
                continue
            out["_seconds"] = time.perf_counter() - t0
            out["_usage"] = j.get("usage", {})
            cache[q] = out
            path.write_text(json.dumps(cache, indent=1))
            break
    return cache
