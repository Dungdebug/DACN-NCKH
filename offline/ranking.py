"""Local paragraph ranking. Training needs sklearn. Serving uses JSON and stdlib."""

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


def fold(s):
    return "".join(
        c
        for c in unicodedata.normalize(
            "NFD", s.lower().replace("đ", "d").replace("Đ", "D")
        )
        if not unicodedata.combining(c)
    )


def words(s):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", s.lower()))


def grams(t, n):
    return set(zip(*(t[i:] for i in range(n))))


def ratio(a, b):
    return len(a & b) / max(1, len(a))


def sentences(s):
    return re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9])|\n+", s)


STOP = set(
    "là gì nào của trong có được và thì cho biết về từ ở những các một mà theo này hãy với đã khi do vào ra để như ai bao nhiêu sao thế hay không tài liệu hỏi".split()
)


class Terms:
    def __init__(self, s):
        self.w = words(s)
        self.set = set(self.w)
        self.f = words(fold(s))
        self.fs = set(self.f)
        self.bi_acc = grams(self.w, 2)
        self.bi = grams(self.f, 2)
        self.tri = grams(self.f, 3)
        self.content = self.set - STOP or self.set
        self.nums = {x for x in self.set if x.isdigit()}
        self.names = {
            x.lower() for x in re.findall(r"\b[A-ZÀ-Ỹ]\w*", s) if x.lower() not in STOP
        }


class Passage(Terms):
    def __init__(self, s):
        super().__init__(s)
        self.sents = [set(words(l)) for l in sentences(s)]
        self.tf = Counter(self.f)
        self.folded_sents = [set(words(l)) for l in sentences(fold(s))]


class Index:
    def __init__(self, texts):
        self.docs = [Passage(s) for s in texts]
        self.inv = defaultdict(list)
        avg = sum(len(d.w) for d in self.docs) / max(1, len(texts))
        self.norm = [1.2 * (0.25 + 0.75 * len(d.w) / max(avg, 1)) for d in self.docs]
        for i, d in enumerate(self.docs):
            for t, f in d.tf.items():
                self.inv[t].append(
                    (i, 2.2 * f / (f + 1.2 * (0.25 + 0.75 * len(d.w) / max(avg, 1))))
                )
        self.idf = {
            t: math.log((len(texts) + 1) / (len(p) + 0.5)) for t, p in self.inv.items()
        }

    def candidates(self, q, limit=30, allowed=None):
        scores = defaultdict(float)
        for t in sorted(q.fs):
            for i, x in self.inv.get(t, ()):
                if allowed is None or i in allowed:
                    scores[i] += self.idf[t] * x
        return sorted(scores, key=lambda i: (-scores[i], i))[:limit]

    def features(self, q, i):
        d = self.docs[i]
        total = sum(self.idf.get(t, 4) for t in sorted(q.fs)) or 1
        hit = q.fs & d.fs
        weighted = sum(self.idf[t] for t in sorted(hit)) / total
        return [
            weighted,
            ratio(q.fs, d.fs),
            ratio(q.set, d.set),
            ratio(q.content, d.set),
            ratio(q.bi, d.bi),
            ratio(q.tri, d.tri),
            len(q.bi & d.bi),
            len(q.tri & d.tri),
            len(q.content & d.set),
            max((ratio(q.content, a) for a in d.sents), default=0),
            ratio(q.names, d.set),
            len(q.names - d.set),
            len(q.nums - d.set),
            len(q.content - d.set),
            len(d.w),
            len(q.w),
            sum(min(3, d.tf[t]) for t in hit) / max(1, len(q.w)),
        ]

    def rank(self, q, ids):
        return sorted(
            ((predict(self.features(q, i)), i) for i in ids),
            key=lambda x: (-x[0], x[1]),
        )


@lru_cache
def model():
    return json.loads(
        Path(__file__).with_name("ranker.json").read_text(encoding="utf8")
    )


def predict(x):
    m = model()
    s = m["bias"]
    for tree in m["trees"]:
        j = 0
        while tree[j][0] >= 0:
            f, threshold, left, right = tree[j]
            j = left if x[f] <= threshold else right
        s += tree[j][1]
    return 1 / (1 + math.exp(-s))


@lru_cache
def linear():
    return json.loads(
        Path(__file__).with_name("pairwise.json").read_text(encoding="utf8")
    )["weights"]


def pair_features(idx, q, i):
    d = idx.docs[i]
    hit = sorted(q.fs & d.fs)
    z = sum(idx.idf[t] for t in hit)
    tf = sum(idx.idf[t] * d.tf[t] * 2.2 / (d.tf[t] + idx.norm[i]) for t in hit)
    # ordered phrase and sentence evidence, accent-sensitive and folded
    rare = lambda g: sum(sum(idx.idf.get(t, 0) for t in w) / len(w) for w in sorted(g))
    s = max(
        (
            sum(idx.idf.get(t, 0) for t in sorted(q.fs & sent))
            for sent in d.folded_sents
        ),
        default=0.0,
    )
    return [
        tf,
        z,
        s,
        rare(q.bi & d.bi),
        rare(q.tri & d.tri),
        len(q.content & d.set),
        len(q.bi_acc & d.bi_acc),
        len(q.names & d.set),
        len(q.nums & d.set),
        math.log(1 + len(d.w)),
        len(q.fs & d.fs),
        len(q.tri & d.tri),
        max((len(sent & q.content) for sent in d.sents), default=0),
    ]


def paired(idx, q, ids):
    return sorted(
        (
            (sum(x * y for x, y in zip(linear(), pair_features(idx, q, i))), i)
            for i in ids
        ),
        key=lambda x: (-x[0], x[1]),
    )
