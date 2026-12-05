"""Run retrieval pipelines on TREC CT and score them.

  python -m trialmatch.run dev    # 2021: full grid, writes results/dev/* and results/frozen.json
  python -m trialmatch.run test   # 2022: only the pipelines fixed in PREREG.md + frozen.json
  python -m trialmatch.run rewrite [llm_sym|llm_dx]  # 2021 only: amendment 2 query rewrites (exploratory)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import methods as M
from .data import load_corpus, qrels, topics
from .metrics import evaluate, mean, randomization_test

ROOT = Path(__file__).resolve().parents[1]
LAMBDAS = [0.0, 0.25, 0.5, 1.0]
RERANKERS = {"bge": "BAAI/bge-reranker-base", "medcpt": "ncbi/MedCPT-Cross-Encoder"}
RERANK_DEPTH = 30


def load_env() -> None:
    for p in (ROOT.parent / ".env", Path("E:/harmony-work/.env")):
        if p.exists():
            for line in p.read_text().splitlines():
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())


class Year:
    """Everything needed to execute pipelines for one TREC year, built lazily and cached."""

    def __init__(self, year: int):
        from .llm import extract

        self.year = year
        self.trials = load_corpus(year)
        self.by_id = {t.nct: t for t in self.trials}
        self.notes = topics(year)
        self.qrels = qrels(year)
        llm = extract(self.notes, year)
        self.queries = {
            "note": self.notes,
            "llm": {q: (llm[q].get("query") or "; ".join(llm[q].get("conditions", []))) for q in self.notes},
        }
        self.demo = {q: M.age_sex(n) for q, n in self.notes.items()}
        self.llm_meta = llm
        self._bm25 = self._dense = {}
        self._bm25, self._dense, self._rr = None, {}, {}

    def add_query(self, variant: str) -> None:
        """Add another LLM rewrite as a query type (e.g. "llm_sym"), from its own cache."""
        from .llm import extract

        out = extract(self.notes, self.year, variant)
        self.queries[variant] = {q: (out[q].get("query") or "; ".join(out[q].get("conditions", [])))
                                 for q in self.notes}

    def bm25(self):
        if self._bm25 is None:
            self._bm25 = M.BM25(self.trials)
        return self._bm25

    def dense(self, mode: str):
        if mode not in self._dense:
            self._dense[mode] = M.Dense(self.trials, mode=mode)
        return self._dense[mode]

    def reranker(self, name: str):
        if name not in self._rr:
            self._rr[name] = M.CrossEncoderReranker(RERANKERS[name])
        return self._rr[name]

    def first_stage(self, kind: str, query: str, lam: float | None):
        if kind == "bm25":
            return self.bm25().search(query)
        if kind == "dense_whole":
            return self.dense("whole").search(query)
        if kind == "dense_pass":
            return self.dense("passages").search(query)
        if kind == "dense_crit":
            return self.dense("passages").search(query, lam=lam)
        if kind == "dense_rel":  # exploratory, amendment 1
            return self.dense("passages").search(query, lam=lam, relative=True)
        raise ValueError(kind)

    def execute(self, spec: dict) -> tuple[dict[str, list[str]], float]:
        """Return ({topic: ranked ids}, mean seconds per query)."""
        run, secs = {}, []
        for q in self.notes:
            t0 = time.perf_counter()
            text = self.queries[spec["query"]][q]
            if spec["first"] == "rrf":
                a = self.first_stage("bm25", text, None)
                b = self.first_stage(spec["dense"], text, spec.get("lam"))
                ranked = M.rrf(a, b)
            else:
                ranked = self.first_stage(spec["first"], text, spec.get("lam"))
            ids = [d for d, _ in ranked]
            if spec.get("filter"):
                age, sex = self.demo[q]
                ids = [d for d in ids if M.demographic_ok(self.by_id[d], age, sex)]
            if spec.get("rerank"):
                head = [self.by_id[d] for d in ids[:RERANK_DEPTH]]
                rq = self.queries[spec.get("rerank_query", "note")][q]
                ids = [d for d, _ in self.reranker(spec["rerank"]).rerank(rq, head)] + ids[RERANK_DEPTH:]
            run[q] = ids[:1000]
            secs.append(time.perf_counter() - t0)
        return run, sum(secs) / len(secs)


def name_of(spec: dict) -> str:
    s = f"{spec['query']}:{spec['first']}"
    if spec["first"] == "rrf":
        s += f"(bm25+{spec['dense']}{'' if spec.get('lam') is None else '@' + str(spec['lam'])})"
    elif spec.get("lam") is not None:
        s += f"@{spec['lam']}"
    if spec.get("filter"):
        s += "+filter"
    if spec.get("rerank"):
        s += f"+rerank={spec['rerank']}({spec.get('rerank_query', 'note')})"
    return s


def score(Y: Year, spec: dict, out_dir: Path, results: dict, fname: str = "results.json") -> dict:
    name = name_of(spec)
    if name in results:
        return results[name]
    run, sec = Y.execute(spec)
    per = evaluate(run, Y.qrels)
    res = {"spec": spec, "seconds_per_query": sec, **{m: mean(v) for m, v in per.items()},
           "per_topic": per}
    results[name] = res
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    with (out_dir / "runs" / (name.replace(":", "_").replace("/", "_") + ".tsv")).open("w") as f:
        for q, ids in run.items():
            for r, d in enumerate(ids[:100]):
                f.write(f"{q}\t{d}\t{r + 1}\n")
    print(f"{name:70s} nDCG@10 {res['nDCG@10']:.3f}  P@10 {res['P@10']:.3f}  MRR {res['MRR']:.3f}  "
          f"R@100 {res['R@100']:.3f}  Excl@10 {res['ExclShare@10']:.3f}  {sec * 1000:.0f} ms", flush=True)
    (out_dir / fname).write_text(json.dumps(results, indent=1))
    return res


def table(results: dict, baseline: str) -> str:
    rows = ["| Pipeline | nDCG@10 | P@10 | MRR | R@100 | Excluded share@10 | ms/query | p vs BM25 (nDCG@10) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    base = results[baseline]["per_topic"]["nDCG@10"]
    for name, r in sorted(results.items(), key=lambda x: -x[1]["nDCG@10"]):
        p = randomization_test(r["per_topic"]["nDCG@10"], base) if name != baseline else float("nan")
        rows.append(f"| `{name}` | {r['nDCG@10']:.3f} | {r['P@10']:.3f} | {r['MRR']:.3f} | {r['R@100']:.3f} "
                    f"| {r['ExclShare@10']:.3f} | {1000 * r['seconds_per_query']:.0f} | "
                    f"{'' if p != p else f'{p:.4f}'} |")
    return "\n".join(rows)


def dev() -> None:
    Y = Year(2021)
    out = ROOT / "results" / "dev"
    out.mkdir(parents=True, exist_ok=True)
    rf = out / "results.json"
    results = json.loads(rf.read_text()) if rf.exists() else {}
    for qtype in ("note", "llm"):
        for filt in (False, True):
            score(Y, dict(query=qtype, first="bm25", filter=filt), out, results)
            score(Y, dict(query=qtype, first="dense_whole", filter=filt), out, results)
            score(Y, dict(query=qtype, first="dense_pass", filter=filt), out, results)
            for lam in LAMBDAS:
                score(Y, dict(query=qtype, first="dense_crit", lam=lam, filter=filt), out, results)
    # Hybrid with the best dense variant of each query type
    for qtype in ("note", "llm"):
        dense = [r for r in results.values() if r["spec"]["query"] == qtype
                 and r["spec"]["first"].startswith("dense") and not r["spec"].get("filter")]
        best = max(dense, key=lambda r: r["nDCG@10"])["spec"]
        for filt in (False, True):
            score(Y, dict(query=qtype, first="rrf", dense=best["first"], lam=best.get("lam"), filter=filt),
                  out, results)
    # Re-rank the best first stage
    first = max((r for r in results.values() if not r["spec"].get("rerank")), key=lambda r: r["nDCG@10"])["spec"]
    for rr in RERANKERS:
        for rq in ("note", "llm"):
            score(Y, {**first, "rerank": rr, "rerank_query": rq}, out, results)
    final = max(results.values(), key=lambda r: r["nDCG@10"])["spec"]
    best_lam = max((r for r in results.values() if r["spec"]["first"] == "dense_crit"
                    and r["spec"]["query"] == "note" and not r["spec"].get("filter")),
                   key=lambda r: r["nDCG@10"])["spec"]["lam"]
    frozen = {"final": final, "baseline": dict(query="note", first="bm25", filter=False),
              "h2_passages": dict(query="note", first="dense_pass", filter=False),
              "h2_criteria": dict(query="note", first="dense_crit", lam=best_lam, filter=False)}
    (ROOT / "results" / "frozen.json").write_text(json.dumps(frozen, indent=1))
    md = ["# Development results: TREC CT 2021 (75 topics)", "",
          f"Ranking universe: {len(Y.trials)} judged trials. Generated by `python -m trialmatch.run dev`.", "",
          table(results, "note:bm25"), "", f"Frozen for the test set: `{name_of(final)}`"]
    (out / "dev_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


REWRITES = ("llm_sym", "llm_dx")  # amendment 2: symptom-only (v2), then keep-stated-diagnoses (v3)


def rewrite(variant: str = "llm_sym") -> None:
    """Amendment 2 (exploratory): the frozen Final pipeline with another query rewrite.

    2021 only: this was motivated by 2022 failures, so 2022 cannot judge it. Written to
    results/dev/rewrite.json so it can never be picked as Final."""
    if variant not in REWRITES:
        raise ValueError(f"unknown rewrite {variant!r}; one of {REWRITES}")
    Y = Year(2021)
    Y.add_query(variant)
    out = ROOT / "results" / "dev"
    rf = out / "rewrite.json"
    results = json.loads(rf.read_text()) if rf.exists() else {}
    final = json.loads((ROOT / "results" / "frozen.json").read_text())["final"]
    stages = [{k: v for k, v in final.items() if k not in ("rerank", "rerank_query")},
              {"query": final["query"], "first": final["dense"], "lam": final["lam"], "filter": final["filter"]},
              final]

    def as_variant(spec: dict, v: str) -> dict:
        return {**spec, "query": v, **({"rerank_query": v} if spec.get("rerank") else {})}

    for spec in stages:  # first stage, then fusion, then the full pipeline: shows where it changes
        score(Y, as_variant(spec, variant), out, results, "rewrite.json")
    main = json.loads((out / "results.json").read_text())
    shown = {**{name_of(sp): main[name_of(sp)] for sp in stages + [dict(query="note", first="bm25", filter=False)]},
             **results}
    old = main[name_of(final)]["per_topic"]["nDCG@10"]
    md = ["# Exploratory: query rewrites (PREREG amendment 2), 2021 dev only", "",
          table(shown, "note:bm25"), ""]
    for v in REWRITES:
        name = name_of(as_variant(final, v))
        if name not in results:
            continue
        new = results[name]["per_topic"]["nDCG@10"]
        d, n = paired_delta(new, old)
        md.append(f"- Full pipeline, {v} vs frozen llm: mean paired difference {d:+.3f} nDCG@10 over {n} topics, "
                  f"randomisation p = {randomization_test(new, old):.4f}; "
                  f"better on {sum(new[q] > old[q] for q in old)}, worse on {sum(new[q] < old[q] for q in old)}.")
    (out / "rewrite_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def test() -> None:
    frozen = json.loads((ROOT / "results" / "frozen.json").read_text())
    Y = Year(2022)
    out = ROOT / "results" / "test"
    out.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    for spec in frozen.values():
        score(Y, spec, out, results)
    report_test(len(Y.trials))


def paired_delta(a: dict[str, float], b: dict[str, float]) -> tuple[float, int]:
    """Mean of a - b over topics where both are defined (the same topics the test uses)."""
    keys = [q for q in a if q in b and not (math.isnan(a[q]) or math.isnan(b[q]))]
    return float(np.mean([a[q] - b[q] for q in keys])), len(keys)


def report_test(n_trials: int) -> None:
    """Verdict from results/test/results.json (re-runnable without touching the rankings).

    Excluded share@10 is undefined (NaN) for a topic with no judged trial in the top 10, and
    different runs have different undefined topics, so the H2 difference is paired over the
    topics where both runs are defined. ms/query is in results/test/latency.json: the
    seconds_per_query recorded during the run include building the 2022 index, which
    happens lazily inside the first query."""
    frozen = json.loads((ROOT / "results" / "frozen.json").read_text())
    out = ROOT / "results" / "test"
    results = json.loads((out / "results.json").read_text())
    b = results[name_of(frozen["baseline"])]["per_topic"]
    f = results[name_of(frozen["final"])]["per_topic"]
    p_ = results[name_of(frozen["h2_passages"])]["per_topic"]
    c_ = results[name_of(frozen["h2_criteria"])]["per_topic"]
    d, n1 = paired_delta(f["nDCG@10"], b["nDCG@10"])
    p1 = randomization_test(f["nDCG@10"], b["nDCG@10"])
    h2, n2 = paired_delta(c_["ExclShare@10"], p_["ExclShare@10"])
    p2 = randomization_test(c_["ExclShare@10"], p_["ExclShare@10"])
    verdict = {"H1_delta_nDCG@10": d, "H1_topics": n1, "H1_p": p1, "H1_pass": bool(d >= 0.03 and p1 < 0.05),
               "H2_delta_excluded_share_paired": h2, "H2_topics": n2, "H2_p": p2,
               "H2_supported": bool(h2 < 0 and p2 < 0.05)}
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1))
    lat_f = out / "latency.json"
    if lat_f.exists():
        lat = json.loads(lat_f.read_text())
        for name, r in results.items():
            if name in lat:
                r["seconds_per_query"] = lat[name] / 1000
    md = ["# Test results: TREC CT 2022 (50 topics), run once", "",
          f"Ranking universe: {n_trials} judged trials. ms/query: warm, median "
          f"(`python -m trialmatch.run latency`).", "", table(results, name_of(frozen["baseline"])),
          "", "```json", json.dumps(verdict, indent=1), "```"]
    (out / "test_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def latency() -> None:
    """Warm per-query latency (median ms) of the frozen pipelines on 2022. Rankings are not re-scored."""
    import statistics

    frozen = json.loads((ROOT / "results" / "frozen.json").read_text())
    Y = Year(2022)
    lat = {}
    for spec in frozen.values():
        Y.execute(spec)  # warm-up: builds indexes, loads models
        times = []
        for q in Y.notes:
            one = dict(Y.notes)
            Y.notes = {q: one[q]}
            t0 = time.perf_counter()
            Y.execute(spec)
            times.append(1000 * (time.perf_counter() - t0))
            Y.notes = one
        lat[name_of(spec)] = statistics.median(times)
        print(f"{name_of(spec):70s} {lat[name_of(spec)]:.0f} ms (median, warm)", flush=True)
    (ROOT / "results" / "test" / "latency.json").write_text(json.dumps(lat, indent=1))
    report_test(len(Y.trials))


def explore() -> None:
    """Amendment 1 (exploratory): relative exclusion penalty. Kept out of results.json so it
    can never be picked as Final; λ chosen on dev, then run once on 2022 next to the frozen runs."""
    out_md = []
    chosen = {}
    for year, tag in ((2021, "dev"), (2022, "test")):
        Y = Year(year)
        out = ROOT / "results" / tag
        out.mkdir(parents=True, exist_ok=True)
        rf = out / "explore.json"
        results = json.loads(rf.read_text()) if rf.exists() else {}
        if tag == "dev":
            for qtype in ("note", "llm"):
                for filt in (False, True):
                    for lam in LAMBDAS[1:]:
                        score(Y, dict(query=qtype, first="dense_rel", lam=lam, filter=filt), out, results, "explore.json")
            for qtype in ("note", "llm"):
                for filt in (False, True):
                    cand = [r for r in results.values() if r["spec"]["query"] == qtype
                            and bool(r["spec"].get("filter")) == filt]
                    chosen[(qtype, filt)] = max(cand, key=lambda r: r["nDCG@10"])["spec"]
        else:
            for spec in chosen.values():
                score(Y, spec, out, results, "explore.json")
        # show the pre-registered BM25 baseline and criteria-aware rows from the same year beside them
        main = json.loads((out / "results.json").read_text())
        shown = {**{k: v for k, v in main.items() if k in ("note:bm25", "note:dense_pass") or
                    v["spec"]["first"] == "dense_crit"}, **results}
        out_md += [f"## {tag} ({year})", "", table(shown, "note:bm25"), ""]
    md = ["# Exploratory: relative exclusion penalty (PREREG amendment 1)", "",
          "Not a pre-registered test and not eligible to be Final. λ for the 2022 rows was the dev best "
          "for each query type and filter setting.", "", *out_md]
    (ROOT / "results" / "explore_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    load_env()
    {"dev": dev, "test": test, "explore": explore, "latency": latency, "rewrite": rewrite}[sys.argv[1]](*sys.argv[2:])
