"""Export screening cases for Keel's trial_screener agent, and score its verdicts.

  python -m trialmatch.screening export   # cases.json + trials.json from the frozen dev pipeline
  python -m trialmatch.screening heldout  # cases_heldout.json: fresh cases, no topic shared with cases.json
  python -m trialmatch.screening score <results.json> [...]

Cases: judged (topic, trial) pairs from the top 10 of the frozen 2021 pipeline, 10 per
gold label (eligible / excluded / not relevant), drawn with a fixed seed. Balanced so
per-class recall is readable; the prevalence in a real top 10 is reported separately.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

from .data import load_corpus, qrels, topics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "screening"
PER_LABEL = 10
LABELS = {0: "not relevant", 1: "excluded", 2: "eligible"}


def export(seed: int = 0, fname: str = "cases.json", avoid_topics: set[str] | None = None) -> None:
    from .run import name_of

    frozen = json.loads((ROOT / "results" / "frozen.json").read_text())
    name = name_of(frozen["final"]).replace(":", "_").replace("/", "_")
    run: dict[str, list[str]] = {}
    for line in (ROOT / "results" / "dev" / "runs" / f"{name}.tsv").read_text().splitlines():
        q, d, r = line.split("\t")
        if int(r) <= 10:
            run.setdefault(q, []).append(d)
    qr, notes = qrels(2021), topics(2021)
    judged = [(q, d, qr[q][d]) for q, ds in run.items() for d in ds if d in qr.get(q, {})]
    prevalence = Counter(LABELS[g] for _, _, g in judged)
    rng = random.Random(seed)
    cases = []
    for g in (2, 1, 0):
        pool = [x for x in judged if x[2] == g and x[0] not in (avoid_topics or set())]
        for q, d, _ in rng.sample(pool, min(PER_LABEL, len(pool))):
            cases.append({"id": f"{q}-{d}", "topic": q, "nct": d, "gold": g, "note": notes[q]})
    by_id = {t.nct: t for t in load_corpus(2021)}
    old = json.loads((OUT / "trials.json").read_text()) if (OUT / "trials.json").exists() else []
    have = {d["nct"] for d in old}
    docs = old + [{k: getattr(by_id[n], k) for k in
                   ("nct", "title", "conditions", "gender", "min_age", "max_age", "inclusion", "exclusion")}
                  for n in dict.fromkeys(c["nct"] for c in cases) if n not in have]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / fname).write_text(json.dumps(cases, indent=1))
    (OUT / "trials.json").write_text(json.dumps(docs))
    (OUT / "top10_prevalence.json").write_text(json.dumps({
        "pipeline": name_of(frozen["final"]), "judged_in_top10": len(judged),
        "unjudged_in_top10": sum(len(v) for v in run.values()) - len(judged), **prevalence}, indent=1))
    print(f"{len(cases)} cases from {len(judged)} judged top-10 pairs; prevalence {dict(prevalence)}")


def score(paths: list[str]) -> None:
    for p in paths:
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        rows = r["results"]
        conf = Counter((x["gold"], x["predicted"]) for x in rows)
        acc = sum(x["gold"] == x["predicted"] for x in rows) / len(rows)
        out = {"model": r["summary"]["model"], "cases": len(rows), "accuracy": acc}
        for g, lab in LABELS.items():
            tp = conf[(g, g)]
            pred = sum(v for (a, b), v in conf.items() if b == g)
            gold = sum(v for (a, b), v in conf.items() if a == g)
            out[f"{lab} precision"] = tp / pred if pred else float("nan")
            out[f"{lab} recall"] = tp / gold if gold else float("nan")
        out["unparsed"] = sum(x["predicted"] is None for x in rows)
        out["confusion gold->pred"] = {f"{LABELS[a]}->{LABELS.get(b, 'none')}": v for (a, b), v in sorted(conf.items(), key=str)}
        out["avg_tokens"] = r["summary"]["avgTokens"]
        out["avg_seconds"] = r["summary"]["avgSeconds"]
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    def heldout() -> None:
        used = {c["topic"] for c in json.loads((OUT / "cases.json").read_text())}
        export(seed=1, fname="cases_heldout.json", avoid_topics=used)

    {"export": lambda: export(), "heldout": heldout, "score": lambda: score(sys.argv[2:])}[sys.argv[1]]()
