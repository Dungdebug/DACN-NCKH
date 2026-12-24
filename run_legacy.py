"""
Launcher for the Nested Learning Document Q&A Chatbot Website (Gemini / ChatGPT Style UI).

Usage:
    python run_chatbot.py
    python run_chatbot.py --port 8080
"""

import argparse
import os
import sys
import uvicorn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Nested Learning Document Q&A Chatbot")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    # Enable 100% homegrown Struct-HOPE + Head 2 + Head 3 for live web UI while respecting explicit env overrides
    os.environ.setdefault("EMBED_BACKEND", "struct_hope")
    os.environ.setdefault("USE_HEAD2_STRUCTURE", "1")
    os.environ.setdefault("USE_HEAD3_RERANK_REFUSAL", "1")

    print("=" * 76)
    print("  NESTED LEARNING DOCUMENT Q&A CHATBOT (Gemini / ChatGPT Modern UI)")
    print("=" * 76)
    print(f"  Truy cập trình duyệt tại : http://{args.host}:{args.port}")
    print("  Nhấn Ctrl+C để dừng server.")
    print("=" * 76)

    uvicorn.run("webapp.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
