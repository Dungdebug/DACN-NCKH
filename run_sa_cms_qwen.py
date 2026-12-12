"""
CLI entry point for the SA-CMS Qwen2.5-3B-Instruct Document Q&A System.

Examples:
  # Fast offline demo using tiny Qwen2 backbone (no 6GB download required)
  python run_sa_cms_qwen.py --demo-tiny --ingest webapp/uploads/BAOCAOCHUYENNGANH.docx --ask "Đề tài sử dụng những công nghệ nào?"

  # Full production run with Qwen/Qwen2.5-3B-Instruct + HuggingFace NLI verifier
  python run_sa_cms_qwen.py --backbone Qwen/Qwen2.5-3B-Instruct --use-hf-nli --ingest path/to/doc.pdf --ask "..."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sa_cms_qwen import SACMSChatbotSystem, SACMSConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="SA-CMS Qwen2.5-3B-Instruct Document Q&A Chatbot")
    parser.add_argument("--backbone", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="HuggingFace backbone model ID")
    parser.add_argument("--repo-dir", type=str, default="sa_cms_store", help="Directory for JSON, index & .safetensors")
    parser.add_argument("--top-k-layers", type=int, default=6, help="Number of top decoder layers for 3-level Gated LoRA")
    parser.add_argument("--demo-tiny", action="store_true", help="Use tiny Qwen2 backbone for fast offline verification")
    parser.add_argument("--use-hf-embedding", action="store_true", help="Enable Vietnamese HuggingFace dense embeddings (BAAI/bge-m3)")
    parser.add_argument("--embed-model", type=str, default="BAAI/bge-m3", help="Vietnamese HuggingFace embedding model ID")
    parser.add_argument("--use-hf-nli", action="store_true", help="Enable HuggingFace Cross-Encoder NLI post-verification")
    parser.add_argument("--ingest", type=str, default="", help="Path to PDF/DOCX/DOC/TXT/MD file to ingest (Phase 1)")
    parser.add_argument("--ask", type=str, default="", help="Question to answer (Phase 2)")
    parser.add_argument("--list-snapshots", action="store_true", help="List available memory snapshots")
    parser.add_argument("--rollback", type=str, default="", help="Rollback memory weights & index to snapshot_id")
    args = parser.parse_args()

    cfg = SACMSConfig(
        backbone_model_id=args.backbone,
        embedding_model_id=args.embed_model,
        use_hf_embedding=args.use_hf_embedding,
        repo_dir=Path(args.repo_dir),
        top_k_layers=args.top_k_layers,
        use_hf_nli=args.use_hf_nli,
    )
    system = SACMSChatbotSystem(config=cfg, demo_tiny=args.demo_tiny)
    print("=== SA-CMS RUNTIME & HARDWARE STATUS ===")
    print(json.dumps(system.get_runtime_status(), ensure_ascii=False, indent=2))

    if args.ingest:
        res = system.ingest_file(Path(args.ingest))
        print("=== PHASE 1 INGESTION REPORT ===")
        print(json.dumps(res, ensure_ascii=False, indent=2))

    if args.list_snapshots:
        print("=== MEMORY SNAPSHOTS ===")
        print(json.dumps([s.to_dict() for s in system.list_snapshots()], ensure_ascii=False, indent=2))

    if args.rollback:
        rb = system.rollback_to_snapshot(args.rollback)
        print("=== ROLLBACK RESULT ===")
        print(json.dumps(rb, ensure_ascii=False, indent=2))

    if args.ask:
        ans = system.ask(args.ask)
        print("=== PHASE 2 GROUNDED QA RESPONSE ===")
        print(json.dumps(ans.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
