#!/usr/bin/env python3
"""Controlled A/B & Ablation Runner for Zero-LLM Document RAG (`hash` vs `struct_hope` + heads)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_LAB_CLI = (
    Path(os.path.expanduser("~"))
    / ".gemini"
    / "config"
    / "plugins"
    / "ai-research-squad"
    / "skills"
    / "ai-research-squad"
    / "scripts"
    / "lab_cli.py"
)


def _git_short_head() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8-sig").strip()
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _peak_memory_mb() -> Dict[str, float]:
    stats: Dict[str, float] = {}
    try:
        import psutil  # type: ignore[import-not-found]

        stats["rss_ram_mb"] = round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            stats["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        pass
    return stats


def _close_engine(engine: Any) -> None:
    vs = getattr(engine, "vector_store", None)
    client = getattr(vs, "_client", None)
    if client is not None and hasattr(client, "close"):
        try:
            client.close()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Controlled Zero-LLM Document RAG Ablation Runner.")
    ap.add_argument("--embed-backend", choices=["hash", "struct_hope"], required=True)
    ap.add_argument("--gold", default="tests/benchmarks/vi_rag_6bucket_gold.jsonl")
    ap.add_argument("--corpus-dir", default="tests/benchmarks/corpus")
    ap.add_argument("--out-pred", required=True)
    ap.add_argument("--out-eval", required=True)
    ap.add_argument("--out-errors", required=True)
    ap.add_argument("--out-per-item", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--use-head2", action="store_true", default=False, help="Reserved for Milestone 2 head")
    ap.add_argument("--use-head3", action="store_true", default=False, help="Reserved for Milestone 3 head")
    ap.add_argument("--lab-cli", default=str(DEFAULT_LAB_CLI))
    args = ap.parse_args()

    os.environ["EMBED_BACKEND"] = args.embed_backend
    os.environ["USE_HEAD2_STRUCTURE"] = "1" if args.use_head2 else "0"
    os.environ["USE_HEAD3_RERANK_REFUSAL"] = "1" if args.use_head3 else "0"
    os.environ["RAG_USE_HEAD2"] = os.environ["USE_HEAD2_STRUCTURE"]
    os.environ["RAG_USE_HEAD3"] = os.environ["USE_HEAD3_RERANK_REFUSAL"]

    gold_path = Path(args.gold)
    corpus_dir = Path(args.corpus_dir)
    out_pred = Path(args.out_pred)
    out_eval = Path(args.out_eval)
    out_errors = Path(args.out_errors)
    out_per_item = Path(args.out_per_item)
    for p in (out_pred, out_eval, out_errors, out_per_item):
        p.parent.mkdir(parents=True, exist_ok=True)

    gold_records = _load_jsonl(gold_path)
    corpus_files = sorted(corpus_dir.glob("*.md"), key=lambda p: p.name)
    if not corpus_files:
        raise SystemExit(f"No .md corpus files found in {corpus_dir}")

    from webapp.rag_engine import DocumentRAGEngine

    tmp_dir = tempfile.mkdtemp(prefix=f"rag_ablation_{args.embed_backend}_")
    engine = None
    try:
        t_init0 = time.perf_counter()
        engine = DocumentRAGEngine(workspace_root=Path(tmp_dir))
        init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

        actual_backend = getattr(engine.vector_store, "embed_backend", "unknown")
        fallback_reason = getattr(engine.vector_store, "embed_fallback_reason", None)
        if actual_backend != args.embed_backend:
            raise RuntimeError(
                f"Requested embed_backend={args.embed_backend!r}, but engine initialized "
                f"with {actual_backend!r} (fallback_reason={fallback_reason!r})."
            )
        if engine.documents:
            raise RuntimeError(f"Expected isolated temp workspace with 0 built-in docs, got {len(engine.documents)}")

        t_up0 = time.perf_counter()
        doc_id_to_stem: Dict[str, str] = {}
        all_uploaded_ids: List[str] = []
        for fpath in corpus_files:
            rec = engine.upload_document(fpath.name, fpath.read_bytes())
            doc_id_to_stem[rec.doc_id] = fpath.stem
            all_uploaded_ids.append(rec.doc_id)
        ingest_ms = round((time.perf_counter() - t_up0) * 1000.0, 2)

        # Warmup query (not timed)
        warmup_q = str(gold_records[0]["query"])
        _ = engine.answer_question(
            warmup_q,
            mode="hybrid_sa_cms",
            active_doc_ids=all_uploaded_ids,
            allow_online=False,
        )

        predictions: List[Dict[str, Any]] = []
        for rec in gold_records:
            qid = str(rec["id"])
            query = str(rec["query"])
            t0 = time.perf_counter()
            res = engine.answer_question(
                query,
                mode="hybrid_sa_cms",
                active_doc_ids=all_uploaded_ids,
                allow_online=False,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            telemetry = res.get("telemetry") or {}
            citations = res.get("citations") or []
            retrieved_doc_ids = [
                doc_id_to_stem.get(str(c.get("doc_id") or ""), str(c.get("doc_id") or ""))
                for c in citations
            ]
            retrieved_sections = [
                str(c.get("section_path") or c.get("section") or "")
                for c in citations
            ]
            predictions.append(
                {
                    "id": qid,
                    "answer": str(res.get("answer") or ""),
                    "refused": bool(telemetry.get("refused", False)),
                    "retrieved_doc_ids": retrieved_doc_ids,
                    "retrieved_sections": retrieved_sections,
                    "latency_ms": latency_ms,
                }
            )

        mem_stats = _peak_memory_mb()
        embed_model = getattr(engine.vector_store, "embed_model", "unknown")
        vs_backend = getattr(engine.vector_store, "backend", "unknown")
        enc = getattr(engine.vector_store, "_neural_encoder", None)
        embed_device = getattr(enc, "device", "cpu") if enc is not None else "cpu"
        total_chunks = len(engine.chunks)
    finally:
        if engine is not None:
            _close_engine(engine)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    out_pred.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in predictions) + "\n",
        encoding="utf-8",
    )

    eval_cmd = [
        sys.executable,
        str(args.lab_cli),
        "eval",
        "--gold",
        str(gold_path),
        "--pred",
        str(out_pred),
        "--out-errors",
        str(out_errors),
        "--out-per-item",
        str(out_per_item),
    ]
    eval_proc = subprocess.run(eval_cmd, capture_output=True, text=True, check=False)
    if eval_proc.returncode != 0:
        sys.stderr.write(eval_proc.stdout + "\n" + eval_proc.stderr + "\n")
        raise SystemExit(eval_proc.returncode)

    summary = json.loads(eval_proc.stdout)
    summary["run_meta"] = {
        "run_name": args.run_name,
        "git_commit": _git_short_head(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embed_backend": args.embed_backend,
        "embed_model": embed_model,
        "embed_device": embed_device,
        "vector_store_backend": vs_backend,
        "use_head2": bool(args.use_head2),
        "use_head3": bool(args.use_head3),
        "corpus_docs": len(corpus_files),
        "total_chunks": total_chunks,
        "init_ms": init_ms,
        "ingest_ms": ingest_ms,
        **mem_stats,
    }
    out_eval.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
