"""Train on hard negatives from blocks of related articles with a fixed seed."""

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from offline.ranking import Index, Terms, pair_features
from research.train import read


def fit(path):
    rows, texts, _ = read(path)
    titles = sorted(set(x["title"] for x in rows))
    rng = random.Random(83)
    rng.shuffle(titles)
    X = []
    n = 0
    for st in range(0, len(titles), 18):
        group = set(titles[st : st + 18])
        samples = [x for x in rows if x["title"] in group]
        corpus = sorted(set(x["context"] for x in samples))
        ids = {t: i for i, t in enumerate(corpus)}
        idx = Index(corpus)
        rng.shuffle(samples)
        for r in samples[:1500]:
            if r["is_impossible"]:
                continue
            n += 1
            i = ids[r["context"]]
            q = Terms(r["question"])
            pos = np.array(pair_features(idx, q, i))
            for j in [k for k in idx.candidates(q, 7) if k != i][:5]:
                X.append(pos - pair_features(idx, q, j))
        print(st, n, len(X), flush=True)
    clf = LogisticRegression(C=0.1, fit_intercept=False, max_iter=500).fit(
        np.vstack([X, -np.array(X)]), [1] * len(X) + [0] * len(X)
    )
    Path("offline/pairwise.json").write_text(
        json.dumps(
            dict(
                weights=clf.coef_[0].tolist(),
                n=n,
                pairs=len(X),
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    fit(sys.argv[1])
