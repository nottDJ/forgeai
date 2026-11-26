"""Hybrid retrieval: BM25 (always) + dense embeddings (fastembed, optional).

The retrieval *parameters* are part of the generated agent definition, so the
optimizer can change them as a targeted fix (top_k, mode, chunk size, query
expansion) without touching the prompt.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from .docs import Chunk

STOP = set("""a an the of to in on for and or is are was were be been being it its this that these those with as at by
from what which who whom whose when where why how do does did can could should would will shall may might must i me my we
our you your he she they them their there here if then than so not no yes any all some about into over under per via
please tell give show much many""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", text.lower())]


def content_terms(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOP and len(t) > 1]


@lru_cache(maxsize=1)
def _embedder():
    if os.getenv("FORGE_DENSE", "1") == "0":
        return None
    try:
        from fastembed import TextEmbedding
        return TextEmbedding("BAAI/bge-small-en-v1.5")
    except Exception:
        return None


class Retriever:
    def __init__(self, chunks: list[Chunk], mode: str = "hybrid"):
        self.chunks = chunks
        self.mode = mode
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
        self.emb = None
        if mode in ("hybrid", "dense") and chunks:
            e = _embedder()
            if e is not None:
                self.emb = np.array(list(e.embed([c.text for c in chunks])))
                self.emb /= np.linalg.norm(self.emb, axis=1, keepdims=True) + 1e-9
            else:
                self.mode = "bm25"

    def search(self, query: str, top_k: int = 4, extra_queries: list[str] | None = None) -> list[dict]:
        if not self.chunks:
            return []
        queries = [query] + list(extra_queries or [])
        fused: dict[int, float] = {}
        dense_sim: dict[int, float] = {}
        for q in queries:
            if self.mode in ("bm25", "hybrid"):
                s = self.bm25.get_scores(tokenize(q))
                for rank, idx in enumerate(np.argsort(-s)[:30]):
                    if s[idx] > 0:
                        fused[int(idx)] = fused.get(int(idx), 0) + 1 / (60 + rank)
            if self.emb is not None and self.mode in ("dense", "hybrid"):
                qv = np.array(list(_embedder().embed([q])))[0]
                qv /= np.linalg.norm(qv) + 1e-9
                sims = self.emb @ qv
                for rank, idx in enumerate(np.argsort(-sims)[:30]):
                    fused[int(idx)] = fused.get(int(idx), 0) + 1 / (60 + rank)
                    dense_sim[int(idx)] = max(dense_sim.get(int(idx), 0), float(sims[idx]))
        order = sorted(fused, key=lambda i: -fused[i])[:top_k]
        qterms = set(content_terms(" ".join(queries)))
        out = []
        for i in order:
            c = self.chunks[i]
            cterms = set(content_terms(c.text))
            coverage = len(qterms & cterms) / max(1, len(qterms))
            out.append({"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text, "score": round(fused[i], 4),
                        "coverage": round(coverage, 3), "dense": round(dense_sim.get(i, 0.0), 3)})
        return out

    def rank_of(self, query: str, doc_id: str, depth: int = 20) -> int | None:
        """1-based rank of the first chunk from doc_id (used to diagnose retrieval misses)."""
        for r, hit in enumerate(self.search(query, top_k=depth), 1):
            if hit["doc_id"] == doc_id:
                return r
        return None


def semantic_similarity(a: str, b: str) -> float:
    """Cosine similarity of two texts with the dense embedder (0.0 if unavailable)."""
    e = _embedder()
    if e is None:
        return 0.0
    va, vb = list(e.embed([a, b]))
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))
