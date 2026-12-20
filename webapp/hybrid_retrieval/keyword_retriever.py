"""
Keyword Retrieval Channel (Exact Vietnamese Diacritics, Phrases, Bigrams & Identifiers).

100% local & deterministic — zero external AI or network dependencies.
Targets exact keyword presence, quoted terms, technical identifiers (acronyms/codes),
Vietnamese diacritic fidelity, and consecutive bigram matches so exact facts are never
drowned out by bag-of-words frequency or hash-vector collisions.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Set

from webapp.hybrid_retrieval.models import ChannelHit, CorpusView

_KW_STOPWORDS = frozenset({
    "la", "gi", "nhu", "the", "nao", "cho", "toi", "minh", "em", "ban", "hoi", "biet", "hay",
    "xin", "vui", "long", "cua", "cac", "nhung", "mot", "trong", "ngoai", "tren", "duoi",
    "ve", "voi", "va", "hoac", "thi", "de", "duoc", "bi", "co", "khong", "da", "dang", "se",
    "tu", "den", "tai", "theo", "vi", "do", "boi", "nen", "neu", "khi", "nay", "kia", "day",
    "tat", "ca", "toan", "bo", "het", "chi", "tiet", "tom", "tat", "trinh", "bay", "neu",
    "giai", "thich", "phan", "tich", "liet", "ke", "gom", "bao", "nhieu", "chuong", "muc",
    "trang", "tai", "lieu", "file", "noi", "dung",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "not", "can", "will", "what", "which", "who", "when", "where", "why", "how", "into", "about",
})


def strip_accents(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return s


def norm_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", strip_accents((text or "").lower())) if len(t) >= 2 or t.isdigit()]


def diacritic_tokens(text: str) -> Set[str]:
    nfc = unicodedata.normalize("NFC", (text or "").lower())
    return {t for t in re.findall(r"[^\W_]{2,}", nfc) if not t.isascii()}


def make_bigrams(tokens: List[str]) -> Set[str]:
    return {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}


class KeywordRetriever:
    """Exact keyword, Vietnamese diacritic, quoted phrase, and bigram retriever."""

    CHANNEL = "keyword"

    @classmethod
    def search(
        cls,
        query: str,
        corpus: CorpusView,
        allowed_doc_ids: Set[str],
        *,
        subject: str = "",
        top_k: int = 40,
    ) -> List[ChannelHit]:
        if not query or not allowed_doc_ids:
            return []

        q_norm = strip_accents(query.lower())
        q_raw_tokens = norm_tokens(query)
        q_core = [t for t in q_raw_tokens if t not in _KW_STOPWORDS] or q_raw_tokens
        if not q_core:
            return []

        q_core_set = set(q_core)
        q_bigrams = make_bigrams(q_core)
        q_diac = {w for w in diacritic_tokens(query) if strip_accents(w) not in _KW_STOPWORDS}
        quoted_phrases = [
            strip_accents(m.group(1).strip().lower())
            for m in re.finditer(r"[\"']([^\"']{2,60})[\"']", query)
            if m.group(1).strip()
        ]
        subj_norm = strip_accents(subject.strip().lower()) if subject and len(subject.strip()) >= 3 else ""
        tech_codes = {
            w.lower()
            for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-\.]{1,}", query)
            if re.search(r"[A-Z0-9_\-\.]", w) and w.lower() not in _KW_STOPWORDS
        }

        scored: List[ChannelHit] = []
        for ch in corpus.chunks:
            if ch.doc_id not in allowed_doc_ids:
                continue

            tc: Dict[str, int] = getattr(ch, "token_counts", None) or {}
            ch_norm_txt: str = getattr(ch, "norm_text", "") or strip_accents((ch.text or "").lower())
            ch_norm_sec: str = getattr(ch, "norm_section", "") or strip_accents((ch.section or "").lower())
            ch_diac: Set[str] = getattr(ch, "accent_tokens", None) or diacritic_tokens(f"{ch.section} {ch.text}")
            ch_bigrams: Set[str] = getattr(ch, "bigrams", None) or make_bigrams(norm_tokens(f"{ch.section} {ch.text}"))

            matched_core = [t for t in q_core_set if t in tc or t in ch_norm_sec]
            if not matched_core and not quoted_phrases and not tech_codes:
                continue

            cov = len(matched_core) / max(1, len(q_core_set))
            signals: List[str] = []
            score = cov * 2.5

            # Exact Vietnamese diacritic match ratio
            if q_diac and ch_diac:
                d_hits = len(q_diac & ch_diac)
                if d_hits > 0:
                    d_ratio = d_hits / len(q_diac)
                    score += 2.2 * d_ratio
                    signals.append(f"vi_diac:{d_hits}/{len(q_diac)}")
                elif len(q_diac) >= 2 and not tech_codes:
                    # Penalize chunks whose Vietnamese diacritics miss every accented query keyword
                    score *= 0.35

            # Consecutive bigram match
            if q_bigrams:
                bg_hits = len(q_bigrams & ch_bigrams)
                if bg_hits > 0:
                    score += 2.0 * (bg_hits / len(q_bigrams))
                    signals.append(f"bigram:{bg_hits}")

            # Exact subject phrase presence
            if subj_norm and (subj_norm in ch_norm_txt or subj_norm in ch_norm_sec):
                score += 2.6
                signals.append("subject_phrase")

            # Quoted exact phrases
            for qp in quoted_phrases:
                if qp in ch_norm_txt or qp in ch_norm_sec:
                    score += 3.0
                    signals.append(f"quote:{qp[:24]}")

            # Exact technical identifiers / acronyms (e.g., SA-CMS, HOPE, Eq.74, BM25)
            if tech_codes:
                raw_low = f"{ch.section} {ch.text}".lower()
                t_hits = sum(1 for code in tech_codes if code in raw_low)
                if t_hits > 0:
                    score += 2.2 * (t_hits / len(tech_codes))
                    signals.append(f"tech:{t_hits}/{len(tech_codes)}")

            # Full unaccented query substring match
            if len(q_norm) >= 8 and q_norm in ch_norm_txt:
                score += 2.0
                signals.append("exact_query")

            if score <= 0.15:
                continue

            if getattr(ch, "is_boilerplate", False):
                score *= 0.25

            scored.append(
                ChannelHit(
                    chunk_id=ch.chunk_id,
                    chunk=ch,
                    channel=cls.CHANNEL,
                    raw_score=round(score, 4),
                    matched_signals=signals,
                )
            )

        scored.sort(key=lambda h: h.raw_score, reverse=True)
        top_hits = scored[:top_k]
        for r, hit in enumerate(top_hits, 1):
            hit.rank = r
        return top_hits
