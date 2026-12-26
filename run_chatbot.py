"""
Launcher for the Nested Learning Document Q&A Chatbot Website (Gemini / ChatGPT Style UI).

Usage:
    python run_chatbot.py
    python run_chatbot.py --port 8080
"""

import argparse
import os
from pathlib import Path
import socket
import sys

WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import uvicorn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _is_port_in_use(host: str, port: int) -> bool:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((check_host, port)) == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Nested Learning Document Q&A Chatbot")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    # Enable 100% homegrown Struct-HOPE + 6 Unified Heads (H1-H6) for live web UI while respecting explicit env overrides
    os.environ.setdefault("EMBED_BACKEND", "struct_hope")
    os.environ.setdefault("USE_HEAD1_CONTRASTIVE", "1")
    os.environ.setdefault("USE_HEAD2_STRUCTURE", "1")
    os.environ.setdefault("USE_HEAD3_RERANK_REFUSAL", "1")
    os.environ.setdefault("USE_HEAD4_DOC_ROUTER", "1")
    os.environ.setdefault("USE_HEAD5_SPAN", "1")
    os.environ.setdefault("USE_HEAD6_POLARITY", "1")

    if _is_port_in_use(args.host, args.port):
        print(
            f"[!] Cổng {args.port} trên {args.host} đang được tiến trình khác sử dụng.\n"
            f"    Hãy tắt server cũ hoặc chạy với cổng khác: python run_chatbot.py --port {args.port + 1}"
        )
        raise SystemExit(1)

    print("=" * 76)
    print("  NESTED LEARNING DOCUMENT Q&A CHATBOT (Gemini / ChatGPT Modern UI)")
    print("=" * 76)
    print(f"  Truy cập trình duyệt tại : http://{args.host}:{args.port}")
    print("  Nhấn Ctrl+C để dừng server.")
    print("=" * 76)

    uvicorn.run(
        "webapp.server:app",
        host=args.host,
        port=args.port,
        app_dir=str(WORKSPACE_ROOT),
        log_level="info",
    )


if __name__ == "__main__":
    main()
