"""
Phase 1 Air-Gap, Zero-Fabrication & Grounded-v7 Integrity Tests.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.studio.algorithm_map import build_algorithm_lineage_payload


def test_airgap_zero_external_oauth_or_cdn_in_webapp():
    """Verify server.py and frontend assets contain ZERO Google OAuth, GSI, or CDN links."""
    server_src = (ROOT / "webapp" / "server.py").read_text(encoding="utf-8")
    assert "googleapis.com" not in server_src
    assert "auth_google" not in server_src
    assert "urllib.request" not in server_src

    html_src = (ROOT / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
    assert "accounts.google.com" not in html_src
    assert "googleLoginBtn" not in html_src
    assert "cdn.jsdelivr.net" not in html_src
    assert "unpkg.com" not in html_src

    app_js = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
    assert "/api/auth/google" not in app_js
    assert "window.google" not in app_js


def test_zero_fabrication_algorithm_map_and_audit_file():
    """Algorithm map must read real zero_llm_audit.json & never fabricate numbers when files are missing."""
    audit_path = ROOT / "results" / "zero_llm_audit.json"
    assert audit_path.is_file(), "results/zero_llm_audit.json must exist"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["status"] == "PASS"
    assert audit["zero_llm_audit"]["compliant"] is True
    assert audit["zero_llm_audit"]["findings_count"] == 0

    algo = build_algorithm_lineage_payload(ROOT)
    assert algo["zero_llm_verified"] is True
    assert algo["zero_llm_audit_status"] == "PASS"
    assert "results/zero_llm_audit.json" in algo["artifact_sha256"]

    # On an empty directory, algorithm_map must report unverified & [Chưa có dữ liệu], NEVER fake numbers
    empty_algo = build_algorithm_lineage_payload(ROOT / "tests")
    assert empty_algo["zero_llm_verified"] is None
    assert empty_algo["zero_llm_audit_status"] == "unverified"
    assert "[Chưa có dữ liệu]" in empty_algo["layers"][0]["why_better"]


def test_grounded_v7_benchmark_evidence_completeness():
    bench_path = ROOT / "tests" / "benchmarks" / "grounded_v7_benchmark.json"
    assert bench_path.is_file(), "Run scripts/build_grounded_v7_bench.py first"
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    assert data["item_count"] >= 70
    doc_map = {d["doc_id"]: d["text"] for d in data["documents"]}
    bin_yes = sum(1 for it in data["items"] if it.get("binary_gold") == "yes")
    bin_no = sum(1 for it in data["items"] if it.get("binary_gold") == "no")
    assert bin_yes >= 10 and bin_no >= 10, f"Binary split must be balanced: yes={bin_yes}, no={bin_no}"
    for it in data["items"]:
        if not it["should_refuse"]:
            joined = "\n".join(doc_map[did] for did in it["gold_doc_ids"])
            for s in it["supporting_sentences"]:
                assert s in joined
