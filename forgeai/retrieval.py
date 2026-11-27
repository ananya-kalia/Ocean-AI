"""Retrieval: BM25 (always available), dense (Ollama embeddings), hybrid (reciprocal-rank fusion)."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .docs import Chunk, Document, chunk_documents
from .textutil import content_tokens


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.4, b: float = 0.72):
        self.k1, self.b = k1, b
        self.docs = [content_tokens(t) for t in texts]
        self.tf = [Counter(d) for d in self.docs]
        self.len = [len(d) for d in self.docs]
        self.avg = sum(self.len) / max(1, len(self.len))
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = content_tokens(query)
        out = np.zeros(len(self.docs), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            out[i] = s
        return out


class Retriever:
    def __init__(self, docs: list[Document], cfg: dict, llm=None, embedder=None):
        """cfg keys: chunk_size, chunk_overlap, top_k, mode (bm25|dense|hybrid), query_expansion (bool)."""
        self.cfg = cfg
        self.llm = llm
        self.embedder = embedder
        self.chunks = chunk_documents(docs, int(cfg.get("chunk_size", 180)), int(cfg.get("chunk_overlap", 30)))
        self.bm25 = BM25([c.text for c in self.chunks])
        self.mode = cfg.get("mode", "hybrid")
        self.vecs = None
        if self.mode in ("dense", "hybrid"):
            if embedder is None:
                self.mode = "bm25"  # graceful degradation, recorded in definition at build time
            else:
                self.vecs = embedder.embed([c.text for c in self.chunks])

    def _rank(self, query: str) -> list[tuple[int, float]]:
        bm = self.bm25.scores(query)
        if self.mode == "bm25" or self.vecs is None:
            order = np.argsort(-bm)
            return [(int(i), float(bm[i])) for i in order]
        qv = self.embedder.embed([f"search_query: {query}"])[0]
        dense = self.vecs @ qv
        if self.mode == "dense":
            order = np.argsort(-dense)
            return [(int(i), float(dense[i])) for i in order]
        # reciprocal-rank fusion
        k = 60
        rrf = np.zeros(len(self.chunks), dtype=np.float32)
        for arr in (bm, dense):
            for r, i in enumerate(np.argsort(-arr)):
                rrf[i] += 1.0 / (k + r + 1)
        order = np.argsort(-rrf)
        return [(int(i), float(rrf[i])) for i in order]

    def expand(self, query: str) -> list[str]:
        if not self.cfg.get("query_expansion") or self.llm is None:
            return [query]
        from pydantic import BaseModel

        class Rewrites(BaseModel):
            rewrites: list[str]

        try:
            out = self.llm.structured(
                [
                    {
                        "role": "user",
                        "content": "Rewrite this question as 2 short alternative search queries using the formal "
                        "vocabulary a policy/catalogue document would use. Do not answer it.\nQuestion: " + query,
                    }
                ],
                Rewrites,
                max_tokens=150,
            )
            return [query] + [r for r in out.rewrites[:2] if r.strip()]
        except Exception:
            return [query]

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or int(self.cfg.get("top_k", 5))
        queries = self.expand(query)
        if len(queries) == 1:
            ranked = self._rank(query)[:k]
            return [Hit(self.chunks[i], s, r) for r, (i, s) in enumerate(ranked)]
        fused: dict[int, float] = {}
        for qi, q in enumerate(queries):
            w = 1.0 if qi == 0 else 0.7
            for r, (i, _) in enumerate(self._rank(q)[: k * 3]):
                fused[i] = fused.get(i, 0.0) + w / (60 + r + 1)
        order = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [Hit(self.chunks[i], s, r) for r, (i, s) in enumerate(order)]

    def rank_of_text(self, query: str, needle_check, depth: int = 40) -> int | None:
        """1-based rank of the first chunk satisfying needle_check(chunk_text) - used by the critic
        to tell 'just outside top_k' from 'not findable at all'."""
        for r, (i, _) in enumerate(self._rank(query)[:depth]):
            if needle_check(self.chunks[i].text):
                return r + 1
        return None
