"""
Launcher for the Nested Learning Document Q&A Chatbot Website (Gemini / ChatGPT Style UI).

Usage:
    py run_chatbot.py
    py run_chatbot.py --port 8080
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=SyntaxWarning)
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import uvicorn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Nested Learning Document Q&A Chatbot")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    # Enable 100% homegrown Struct-HOPE + Head 2 + Head 3 for live web UI while respecting explicit env overrides
    from pathlib import Path

    root = Path(__file__).resolve().parent
    ready = (root / "data/struct_hope_bin/bpe_8k_struct.json").is_file() and any(
        (root / "checkpoints" / folder / "best.pt").is_file() for folder in ("struct_hope_sft", "struct_hope")
    )
    os.environ.setdefault("EMBED_BACKEND", "struct_hope" if ready else "hash")
    for flag in ("USE_HEAD2_STRUCTURE", "USE_HEAD3_RERANK_REFUSAL"):
        os.environ.setdefault(flag, "1" if ready else "0")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if not ready:
        print("Thiếu encoder Struct-HOPE. Mặc định dùng hash cục bộ và bộ học bố cục.")

    print("=" * 76)
    print("  NESTED LEARNING DOCUMENT Q&A CHATBOT (Gemini / ChatGPT Modern UI)")
    print("=" * 76)
    print(f"  Truy cập trình duyệt tại : http://{args.host}:{args.port}")
    print("  Nhấn Ctrl+C để dừng server.")
    print("=" * 76)

    uvicorn.run("webapp.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
