"""Compare retrieval against original Drive code with identical, unlabeled candidate paragraphs."""

import hashlib
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from offline.ranking import Index, Terms, model, paired
from research import baseline as original_module
from research.baseline import DocChunk, DocumentRAGEngine, tokenize
from research.train import read


def baseline(texts):
    original_module.strip_accents = lru_cache(8192)(original_module.strip_accents)
    b = DocumentRAGEngine.__new__(DocumentRAGEngine)
    b.chunks = []
    for i, s in enumerate(texts):
        toks = tokenize(s)
        b.chunks.append(DocChunk(str(i), "d", "corpus", "", s, toks, Counter(toks)))
    b._rebuild_index()
    return b


if __name__ == "__main__":
    train, ts, _ = read(sys.argv[1])
    rows, docs, ids = read(sys.argv[2])
    assert (
        hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() == model()["sha256"]
    )
    tq = {r["question"].casefold().strip() for r in train}
    shared = set(ts) & set(docs)
    idx = Index(docs)
    base = baseline(docs)
    counts = Counter()
    out = []
    for r in rows:
        if r["context"] in shared or r["question"].strip().casefold() in tq:
            continue
        q = Terms(r["question"])
        c = idx.candidates(q)
        rank = paired(idx, q, c)
        if r["is_impossible"]:
            counts["impossible"] += 1
            continue
        counts["n"] += 1
        i = ids[r["context"]]
        a = [int(v["chunk_id"]) for v in base.retrieve(r["question"], 5, ["d"])]
        b = [j for _, j in rank]
        result = {
            "id": r["id"],
            "title": r["title"],
            "gold": i,
            "baseline": a,
            "learned": b[:5],
            "stage1": c[:5],
            "score": rank[0][0] if rank else None,
        }
        out.append(result)
        for k, l in [("original", a), ("stage1", c), ("learned", b)]:
            for n in (1, 5):
                counts[f"{k}@{n}"] += i in l[:n]
        counts["wins"] += i in b[:1] and i not in a[:1]
        counts["losses"] += i not in b[:1] and i in a[:1]
    counts["candidates"] = len(docs)
    counts["excluded"] = len(rows) - len(out) - counts["impossible"]
    Path("research/predictions.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf8"
    )
    Path("research/results.json").write_text(json.dumps(counts, indent=2))
    print(counts)
