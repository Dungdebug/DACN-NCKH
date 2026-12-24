"""Cluster bootstrap of paired top-1 differences, by article title."""

import json
from collections import defaultdict
from pathlib import Path
import numpy as np

groups = defaultdict(list)
for row in json.loads(Path("research/predictions.json").read_text(encoding="utf8")):
    delta = int(row["gold"] in row["learned"][:1]) - int(
        row["gold"] in row["baseline"][:1]
    )
    groups[row["title"]].append(delta)
data = np.array([(sum(v), len(v)) for v in groups.values()])
boot = data[np.random.default_rng(43).integers(len(data), size=(10000, len(data)))].sum(
    1
)
print(
    "Titles",
    len(data),
    "improved",
    sum(data[:, 0] > 0),
    "95% interval (pp)",
    100 * np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]),
)
