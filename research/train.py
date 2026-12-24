import hashlib
import json
import math
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from sklearn.ensemble import GradientBoostingClassifier

from offline.ranking import Index, Terms


def read(path):
    rows = pq.read_table(path).to_pylist()
    texts = sorted(set(r["context"] for r in rows))
    ids = {s: i for i, s in enumerate(texts)}
    return rows, texts, ids


if __name__ == "__main__":
    rows, texts, ids = read(sys.argv[1])
    idx = Index(texts)
    rng = random.Random(43)
    rng.shuffle(rows)
    X = []
    y = []
    for r in rows[:12000]:
        q = Terms(r["question"])
        i = ids[r["context"]]
        neg = [j for j in idx.candidates(q, 12) if j != i]
        for j in [i] + neg[:2] + neg[5:6]:
            X.append(idx.features(q, j))
            y.append(int(j == i and not r["is_impossible"]))
    print("pairs", len(y), sum(y), flush=True)
    clf = GradientBoostingClassifier(
        n_estimators=90, max_depth=4, min_samples_leaf=25, random_state=43
    ).fit(X, y)
    trees = []
    for est in clf.estimators_[:, 0]:
        t = est.tree_
        trees.append(
            [
                [
                    int(f),
                    float(t.threshold[i])
                    if f >= 0
                    else float(t.value[i, 0, 0]) * clf.learning_rate,
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                ]
                for i, f in enumerate(t.feature)
            ]
        )
    data = dict(
        bias=math.log(sum(y) / (len(y) - sum(y))),
        trees=trees,
        pairs=len(y),
        positives=sum(y),
        sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),
    )
    Path("offline/ranker.json").write_text(json.dumps(data))
