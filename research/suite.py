"""End-to-end project fixture benchmark. Neither legacy engine loads an external LM."""

import json
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from offline.memory import Library
from offline.ranking import fold, words
from research.baseline import DocumentRAGEngine as Original
from webapp.evidence_verifier import STANDARD_REFUSAL_MESSAGE
from webapp.rag_engine import DocumentRAGEngine as Previous


def norm(s):
    return " " + " ".join(words(fold(s))) + " "


def main(d):
    root = Path("tests/benchmarks")
    qs = [
        json.loads(s)
        for s in (root / "vi_rag_6bucket_gold.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    rows = []
    for name, cls in [
        ("baseline", Original),
        ("previous_no_checkpoint", Previous),
        ("offline", Library),
    ]:
        app = cls(d / name)
        for path in sorted((root / "corpus").glob("*.md")):
            (app.add if cls == Library else app.upload_document)(
                path.name, path.read_bytes()
            )
        metrics = defaultdict(list)
        for q in qs:
            if cls == Library:
                a = app.ask(q["query"], q["id"])
                c = a["sources"]
                doc = c[0]["name"] if c else ""
            else:
                a = app.answer_question(q["query"])
                c = a["citations"]
                doc = c[0]["doc_name"] if c else ""
            ans = a["answer"]
            refused = not c or STANDARD_REFUSAL_MESSAGE in ans
            m = {}
            if q["should_refuse"]:
                m["refused_ood"] = int(refused)
            else:
                m["right_doc"] = int(doc in q["gold_doc_names"] and not refused)
                facts = q["required_facts"]
                if facts:
                    m["fact_recall"] = sum(norm(f) in norm(ans) for f in facts) / len(
                        facts
                    )
                    m["all_facts"] = int(m["fact_recall"] == 1)
                m["length"] = len(words(ans))
                m["refused_in"] = int(refused)
            for k, v in m.items():
                metrics[k].append(v)
            rows.append(
                dict(
                    engine=name,
                    id=q["id"],
                    query=q["query"],
                    answer=ans,
                    source=doc,
                    **m,
                )
            )
        print(
            name,
            {k: (round(statistics.mean(v), 4), len(v)) for k, v in metrics.items()},
            flush=True,
        )
        if cls == Previous:
            app.vector_store.close()
    Path("research/suite_predictions.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf8"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
