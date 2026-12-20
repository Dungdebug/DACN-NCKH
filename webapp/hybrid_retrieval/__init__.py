"""
Independent Hybrid Retrieval Module for SA-CMS Document Q&A (100% Local, 0% External AI).

Combines four independent local retrieval channels via Weighted Reciprocal Rank Fusion (RRF):
  - KeywordRetriever  : exact Vietnamese diacritics, phrases, bigrams, identifiers
  - BM25Retriever     : Okapi BM25 relevance scoring over indexed chunks
  - VectorRetriever   : local 384-d cosine similarity via LocalVectorStore
  - MetadataRetriever : document title, chapter/section hierarchy, page numbers, tables/figures

Communicates with SA-CMS Core strictly through typed interface models (`RetrievalRequest`,
`HybridRetrievalConfig`, `HybridRetrievalResult`, `CorpusView`).
"""

from webapp.hybrid_retrieval.bm25_retriever import BM25Retriever
from webapp.hybrid_retrieval.fusion import ReciprocalRankFusion
from webapp.hybrid_retrieval.hybrid_engine import HybridRetrievalEngine
from webapp.hybrid_retrieval.keyword_retriever import KeywordRetriever
from webapp.hybrid_retrieval.metadata_retriever import MetadataRetriever
from webapp.hybrid_retrieval.models import (
    ChannelHit,
    CorpusView,
    FusedCandidate,
    HybridRetrievalConfig,
    HybridRetrievalResult,
    RetrievalRequest,
)
from webapp.hybrid_retrieval.reranker import HybridReranker
from webapp.hybrid_retrieval.vector_retriever import VectorRetriever

__all__ = [
    "BM25Retriever",
    "ChannelHit",
    "CorpusView",
    "FusedCandidate",
    "HybridReranker",
    "HybridRetrievalConfig",
    "HybridRetrievalEngine",
    "HybridRetrievalResult",
    "KeywordRetriever",
    "MetadataRetriever",
    "ReciprocalRankFusion",
    "RetrievalRequest",
    "VectorRetriever",
]
