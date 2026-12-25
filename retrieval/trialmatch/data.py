"""TREC Clinical Trials 2021/2022: topics, judgements and the judged-pool corpus."""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DATA = Path(os.environ.get("TRIALS_DATA", "E:/harmony-work/data/trecct"))
EXCL = re.compile(r"exclusion\s+criteria\s*:?", re.I)


@dataclass
class Trial:
    nct: str
    title: str
    conditions: list[str]
    summary: str  # title, conditions, keywords, interventions, brief summary
    inclusion: str
    exclusion: str
    gender: str  # All / Male / Female
    min_age: float | None  # years
    max_age: float | None

    @property
    def full_text(self) -> str:
        return " ".join([self.summary, "Inclusion criteria:", self.inclusion,
                         "Exclusion criteria:", self.exclusion])


def topics(year: int) -> dict[str, str]:
    root = ET.parse(DATA / f"topics{year}.xml").getroot()
    return {t.get("number"): " ".join(t.text.split()) for t in root.iter("topic")}


def qrels(year: int) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for line in (DATA / f"qrels{year}.txt").read_text().splitlines():
        q, _, doc, rel = line.split()
        out[q][doc] = int(rel)
    return dict(out)


def _age(s: str | None) -> float | None:
    if not s or s.strip().upper() in {"N/A", ""}:
        return None
    m = re.match(r"([\d.]+)\s*(\w+)", s)
    if not m:
        return None
    v, unit = float(m.group(1)), m.group(2).lower()
    for u, f in (("year", 1), ("month", 1 / 12), ("week", 1 / 52), ("day", 1 / 365),
                 ("hour", 1 / 8760), ("minute", 1 / 525600)):
        if unit.startswith(u):
            return v * f
    return None


def _txt(el, path: str) -> str:
    x = el.find(path)
    return " ".join(x.text.split()) if x is not None and x.text else ""


def parse_trial(xml_bytes: bytes) -> Trial:
    r = ET.fromstring(xml_bytes)
    crit = _txt(r, "eligibility/criteria/textblock")
    parts = EXCL.split(crit, maxsplit=1)
    inc = re.sub(r"^\s*inclusion\s+criteria\s*:?", "", parts[0], flags=re.I).strip()
    exc = parts[1].strip() if len(parts) > 1 else ""
    conds = [" ".join(c.text.split()) for c in r.findall("condition") if c.text]
    kws = [" ".join(k.text.split()) for k in r.findall("keyword") if k.text]
    ints = [_txt(i, "intervention_name") for i in r.findall("intervention")]
    title = _txt(r, "brief_title")
    summary = ". ".join(x for x in [title, _txt(r, "official_title"), "; ".join(conds),
                                    "; ".join(kws), "; ".join(ints),
                                    _txt(r, "brief_summary/textblock")] if x)
    return Trial(nct=_txt(r, "id_info/nct_id"), title=title, conditions=conds, summary=summary,
                 inclusion=inc, exclusion=exc, gender=_txt(r, "eligibility/gender") or "All",
                 min_age=_age(_txt(r, "eligibility/minimum_age")),
                 max_age=_age(_txt(r, "eligibility/maximum_age")))


def build_corpus(out: Path = DATA / "trials.jsonl") -> Path:
    """Parse only the judged trials out of the five snapshot zips (no full extraction)."""
    wanted = {d for y in (2021, 2022) for docs in qrels(y).values() for d in docs}
    found = 0
    with out.open("w", encoding="utf-8") as f:
        for z in sorted(DATA.glob("part*.zip")):
            with zipfile.ZipFile(z) as zf:
                for name in zf.namelist():
                    nct = Path(name).stem
                    if name.endswith(".xml") and nct in wanted:
                        t = parse_trial(zf.read(name))
                        f.write(json.dumps(t.__dict__) + "\n")
                        found += 1
    print(f"wrote {found} of {len(wanted)} judged trials to {out}")
    return out


def load_corpus(year: int | None = None) -> list[Trial]:
    trials = [Trial(**json.loads(l)) for l in (DATA / "trials.jsonl").open(encoding="utf-8")]
    if year is None:
        return trials
    pool = {d for docs in qrels(year).values() for d in docs}
    return [t for t in trials if t.nct in pool]


if __name__ == "__main__":
    build_corpus()
