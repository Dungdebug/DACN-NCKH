"""
BM25 Retrieval Channel (Okapi BM25 over Existing Document Index).

100% local & deterministic — reuses the existing corpus `df`, `avg_dl`, and `token_counts`
without duplicating memory or re-indexing documents.
"""

from __future__ import annotations

import difflib
import math
import re
from typing import Callable, List, Optional, Set

from webapp.hybrid_retrieval.models import ChannelHit, CorpusView


class BM25Retriever:
    """Independent Okapi BM25 scorer (k1=1.5, b=0.75) with optional bilingual/fuzzy expansion."""

    CHANNEL = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)

    @staticmethod
    def _fuzzy_expand(tokens: List[str], df: dict) -> List[str]:
        if not df:
            return tokens
        vocab = [t for t in df.keys() if len(t) >= 5]
        if not vocab:
            return tokens
        out: List[str] = []
        for qt in tokens:
            out.append(qt)
            if len(qt) >= 5 and qt not in df:
                matches = difflib.get_close_matches(qt, vocab, n=1, cutoff=0.62)
                if matches:
                    out.append(matches[0])
        return out

    def search(
        self,
        query: str,
        corpus: CorpusView,
        allowed_doc_ids: Set[str],
        *,
        expand_tokens_fn: Optional[Callable[[str, bool], List[str]]] = None,
        top_k: int = 40,
    ) -> List[ChannelHit]:
        if not query or not allowed_doc_ids or not corpus.chunks:
            return []

        has_builtin = any(did.startswith("builtin_") for did in allowed_doc_ids)
        if expand_tokens_fn is not None:
            q_tokens = expand_tokens_fn(query, has_builtin)
        else:
            from webapp.hybrid_retrieval.keyword_retriever import norm_tokens
            q_tokens = norm_tokens(query)

        if not q_tokens:
            return []

        q_tokens = self._fuzzy_expand(q_tokens, corpus.df)
        q_unique = list(dict.fromkeys(q_tokens))
        base_set = set(q_unique)

        from webapp.reasoning.semantic_recovery import expand_concept_terms, is_semantic_recovery_enabled

        sem_terms: List[str] = []
        if is_semantic_recovery_enabled():
            sem_terms = [t for t in expand_concept_terms(query, max_terms=8) if t not in base_set]
        all_terms = q_unique + sem_terms

        n_docs = max(1, len(corpus.chunks))
        avg_dl = max(1.0, float(corpus.avg_dl or 1.0))

        acronyms = {a.lower() for a in re.findall(r"\b[A-Z][A-Z0-9-]{1,7}\b", query or "") if len(a) >= 2}
        idf_cache = {
            term: (2.2 if term in acronyms else (0.35 if term not in base_set else 1.0))
            * math.log(1.0 + (n_docs - corpus.df.get(term, 1) + 0.5) / (corpus.df.get(term, 1) + 0.5))
            for term in all_terms
        }

        k1, b = self.k1, self.b
        scored: List[ChannelHit] = []
        for ch in corpus.chunks:
            if ch.doc_id not in allowed_doc_ids:
                continue
            tc = getattr(ch, "token_counts", None) or {}
            dl = max(1, len(getattr(ch, "tokens", []) or []))
            score = 0.0
            matched: List[str] = []
            base_hits = 0
            sem_hits = 0
            for term in all_terms:
                tf = tc.get(term, 0)
                if tf <= 0:
                    continue
                score += idf_cache[term] * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl))
                if term in base_set:
                    base_hits += 1
                    matched.append(term)
                else:
                    sem_hits += 1
                    matched.append(f"~{term}")
            if score <= 0.0 or (base_hits == 0 and sem_hits < 2):
                continue
            if getattr(ch, "is_boilerplate", False):
                score *= 0.30
            scored.append(
                ChannelHit(
                    chunk_id=ch.chunk_id,
                    chunk=ch,
                    channel=self.CHANNEL,
                    raw_score=round(score, 4),
                    matched_signals=matched[:8],
                )
            )

        scored.sort(key=lambda h: h.raw_score, reverse=True)
        top_hits = scored[:top_k]
        for r, hit in enumerate(top_hits, 1):
            hit.rank = r
        return top_hits
