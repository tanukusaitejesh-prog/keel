"""Retrievers: BM25, dense (whole / passages / criteria-aware), fusion, filters, re-rankers."""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

from .data import DATA, Trial

CACHE = DATA / "cache"


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


DEVICE = _device()
BGE_QUERY = "Represent this sentence for searching relevant passages: "


# ---------- BM25 ----------
class BM25:
    def __init__(self, trials: list[Trial]):
        import bm25s
        import Stemmer

        self.ids = [t.nct for t in trials]
        self.stem = Stemmer.Stemmer("english")
        tok = bm25s.tokenize([t.full_text for t in trials], stopwords="en", stemmer=self.stem,
                             show_progress=False)
        self.model = bm25s.BM25(k1=1.5, b=0.75)
        self.model.index(tok, show_progress=False)

    def search(self, query: str, k: int = 1000) -> list[tuple[str, float]]:
        import bm25s

        q = bm25s.tokenize([query], stopwords="en", stemmer=self.stem, show_progress=False)
        docs, scores = self.model.retrieve(q, k=min(k, len(self.ids)), show_progress=False)
        return [(self.ids[i], float(s)) for i, s in zip(docs[0], scores[0])]


# ---------- chunking ----------
def windows(text: str, size: int = 200, stride: int = 150) -> list[str]:
    w = text.split()
    if not w:
        return []
    return [" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - size + stride), stride)]


def field_chunks(t: Trial) -> list[tuple[str, str]]:
    out = [("summary", c) for c in windows(t.summary)]
    out += [("inclusion", c) for c in windows(t.inclusion)]
    out += [("exclusion", c) for c in windows(t.exclusion)]
    return out


# ---------- dense ----------
class Dense:
    """Embeds once per (model, mode) and caches to disk; cosine similarity via dot product."""

    def __init__(self, trials: list[Trial], model: str = "BAAI/bge-small-en-v1.5",
                 mode: str = "passages", batch_size: int = 16):
        from sentence_transformers import SentenceTransformer

        self.model_name, self.mode = model, mode
        self.enc = SentenceTransformer(model, device=DEVICE)
        if DEVICE == "cuda":
            self.enc.half()
        self.enc.max_seq_length = 512
        self.ids = [t.nct for t in trials]
        CACHE.mkdir(parents=True, exist_ok=True)
        tag = re.sub(r"\W", "_", model)
        path = CACHE / f"{tag}_{mode}_{len(trials)}.npy"
        cached = path.exists()
        # keep chunk texts only when they still have to be embedded (they are ~0.5 GB for passages)
        texts, owner, field = [], [], []
        if mode == "whole":
            owner, field = list(range(len(trials))), ["all"] * len(trials)
            if not cached:
                texts = [t.full_text for t in trials]
        else:
            for i, t in enumerate(trials):
                for f, c in field_chunks(t):
                    owner.append(i), field.append(f)
                    if not cached:
                        texts.append(c)
        self.owner, self.field = np.array(owner, dtype=np.int32), np.array(field)
        if cached:
            self.emb = np.load(path)
        else:
            t0 = time.time()
            self.emb = self.enc.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                       show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
            np.save(path, self.emb)
            print(f"embedded {len(texts)} {mode} chunks in {time.time() - t0:.0f}s")

    def chunk_scores(self, query: str) -> np.ndarray:
        prefix = BGE_QUERY if "bge" in self.model_name else ""
        q = self.enc.encode([prefix + query], normalize_embeddings=True)[0]
        return self.emb @ q

    def search(self, query: str, k: int = 1000, lam: float | None = None,
               relative: bool = False) -> list[tuple[str, float]]:
        """lam=None: max over all chunks. lam>=0: criteria-aware max(summary, inclusion) - lam*max(exclusion).

        The pre-registered form scores a trial with no exclusion text as if its exclusion
        similarity were 0, which hands those trials a bonus over every other trial (see
        PREREG amendment 1). relative=True (exploratory) penalises only exclusion text that
        matches the patient better than the trial's own summary/inclusion text:
        pos - lam*max(0, neg - pos), and no penalty when there is no exclusion text."""
        s = self.chunk_scores(query)
        n = len(self.ids)
        if lam is None:
            doc = np.full(n, -np.inf)
            np.maximum.at(doc, self.owner, s)
        else:
            pos, neg = np.full(n, -np.inf), np.full(n, 0.0)
            keep = self.field != "exclusion"
            np.maximum.at(pos, self.owner[keep], s[keep])
            ex = ~keep
            negmax = np.full(n, -np.inf)
            np.maximum.at(negmax, self.owner[ex], s[ex])
            if relative:
                doc = pos - lam * np.maximum(0.0, np.where(np.isfinite(negmax), negmax - pos, 0.0))
            else:
                neg = np.where(np.isfinite(negmax), negmax, 0.0)
                doc = pos - lam * neg
        top = np.argsort(-doc)[:k]
        return [(self.ids[i], float(doc[i])) for i in top]


# ---------- fusion / filters ----------
def rrf(*runs: list[tuple[str, float]], k: int = 60, depth: int = 1000) -> list[tuple[str, float]]:
    score: dict[str, float] = {}
    for run in runs:
        for r, (d, _) in enumerate(run[:depth]):
            score[d] = score.get(d, 0.0) + 1.0 / (k + r + 1)
    return sorted(score.items(), key=lambda x: -x[1])


AGE_UNIT = re.compile(r"\b(\d{1,3})[- ]?(day|week|month)s?[- ]old\b", re.I)
AGE_SEX = [
    re.compile(r"\b(\d{1,3})[- ]?(?:year|yr|yo|y/o|y\.o\.)s?[- ]?(?:old)?\s*-?\s*"
               r"(man|woman|male|female|boy|girl|gentleman|lady|m|f)?\b", re.I),
    re.compile(r"\b(\d{1,3})\s?(M|F)\b"),
]
MALE = {"man", "male", "boy", "gentleman", "m", "he", "his", "him"}
FEMALE = {"woman", "female", "girl", "lady", "f", "she", "her"}


def age_sex(note: str) -> tuple[float | None, str | None]:
    """Earliest age mention wins; sex from the same phrase, else from pronoun counts."""
    found = []
    for pat in AGE_SEX:
        m = pat.search(note)
        if m:
            g = m.group(2).lower() if m.lastindex and m.lastindex >= 2 and m.group(2) else None
            found.append((m.start(), float(m.group(1)), g))
    m = AGE_UNIT.search(note)
    if m:
        per = {"day": 365, "week": 52, "month": 12}[m.group(2).lower()]
        found.append((m.start(), float(m.group(1)) / per, None))
    age = sex = None
    if found:
        _, age, g = min(found)
        sex = "male" if g in MALE else "female" if g in FEMALE else None
    if sex is None:
        words = re.findall(r"[a-z]+", note.lower())
        m_ = sum(w in MALE - {"m"} for w in words)  # single letters are unsafe outside the age phrase
        f_ = sum(w in FEMALE - {"f"} for w in words)
        sex = "male" if m_ > f_ else "female" if f_ > m_ else None
    return age, sex


def demographic_ok(t: Trial, age: float | None, sex: str | None) -> bool:
    if age is not None:
        if t.min_age is not None and age < t.min_age:
            return False
        if t.max_age is not None and age > t.max_age:
            return False
    if sex and t.gender in ("Male", "Female") and t.gender.lower() != sex:
        return False
    return True


# ---------- re-rankers ----------
# MedCPT's main branch has only a pickle checkpoint, which transformers refuses to load
# with torch < 2.6. Hugging Face's conversion bot published the same weights as
# safetensors in PR 3; pin that commit.
REVISIONS = {"ncbi/MedCPT-Cross-Encoder": "75e855e5aaeda1e16da04a894207072d4b0db66a"}


class CrossEncoderReranker:
    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder

        self.name = model
        self.ce = CrossEncoder(model, device=DEVICE, max_length=512, revision=REVISIONS.get(model))
        if DEVICE == "cuda":
            self.ce.model.half()

    def rerank(self, query: str, cands: list[Trial], batch_size: int = 16) -> list[tuple[str, float]]:
        pairs = [(query, f"{t.summary} Inclusion criteria: {t.inclusion}") for t in cands]
        s = self.ce.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        s = np.asarray(s).reshape(len(cands), -1)[:, 0] if np.ndim(s) > 1 else np.asarray(s)
        order = np.argsort(-s)
        return [(cands[i].nct, float(s[i])) for i in order]
