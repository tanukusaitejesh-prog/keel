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

# Amendment 2 (exploratory, dev only): stick to what the note says. The frozen "llm"
# prompt above named diagnoses the note never states (2022 topics 17, 28, 43) and padded
# the query with background conditions (hypertension on topic 4, fatigue on topic 3).
PROMPT_SYM = """You prepare search queries for clinical-trial matching.
Read the patient note and return JSON with keys:
  "age": number or null, "sex": "male" | "female" | null,
  "conditions": list of the patient's current problems, main problem first (max 6),
  "query": one line describing the problem that brought the patient in.
Rules:
- Name a diagnosis only if the note itself states it. If the note does not name the
  diagnosis, describe the symptoms, signs and test findings in short clinical words;
  never infer a diagnosis from them, even an obvious one.
- If the note states the diagnosis behind this visit, lead the query with it and drop
  the symptoms it explains.
- Leave out background conditions (for example a history of hypertension or high
  cholesterol) unless they are part of the current problem.
Use only facts in the note. Return JSON only."""

# v3: llm_sym dropped diagnoses the note states (22 of 42 such 2021 notes) and lost 0.109
# nDCG@10 on dev. Keep stated diagnoses; drop only inferred ones and unrelated history.
PROMPT_DX = """You prepare search queries for clinical-trial matching.
Read the patient note and return JSON with keys:
  "age": number or null, "sex": "male" | "female" | null,
  "conditions": list of the patient's diagnoses and current problems, main problem first (max 6),
  "query": one line built around the problem that brought the patient in.
Rules:
- A diagnosis is stated if the note names it as the patient's, anywhere in the note:
  "diagnosed with X", "X was confirmed", "a patient with X", "CT/biopsy showed X".
  Always keep stated diagnoses, and lead the query with the one behind this visit.
  Never replace a stated diagnosis with its symptoms.
- If the note does not name a diagnosis for the current problem, do not infer one from
  the findings, even an obvious one. Describe the key symptoms, signs and test results
  (with values) instead.
- Leave out other conditions from the patient's history (for example hypertension or
  high cholesterol in a patient seen for joint pain) unless they cause or are part of
  the current problem.
Use only facts in the note. Return JSON only."""

PROMPTS = {"llm": PROMPT, "llm_sym": PROMPT_SYM, "llm_dx": PROMPT_DX}


def extract(notes: dict[str, str], year: int, variant: str = "llm") -> dict[str, dict]:
    # The frozen "llm" cache keeps its original file name; each other prompt gets its own
    # file, so a new prompt can never reuse (or overwrite) the frozen answers.
    stem = "llm_queries" if variant == "llm" else f"{variant}_queries"
    path = DATA / "cache" / f"{stem}_{year}.json"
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
                "messages": [{"role": "system", "content": PROMPTS[variant]}, {"role": "user", "content": note}]})
            if r.status_code in (429, 500, 502, 503):
                time.sleep(float(r.headers.get("retry-after", 20)))
                continue
            if r.status_code == 400 and "json_validate_failed" in r.text:
                continue  # the model's reply was not valid JSON; same as a parse failure below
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
