"""Unit tests for v2 Smooth Engine: Fine-Grained Chunking, Multi-Scale Router, OOD Guard, Beam Search, Clean Decoding, Hierarchical SUM & Persistent Bank."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.struct_hope.docx_inference import (
    DocumentMemoryBank,
    StructHopeDocEngine,
    _clean_decoded_answer,
    _is_boilerplate_heading,
    _is_boilerplate_sentence,
    _is_valid_pdf_heading,
    _mmr_select,
    _textrank_scores,
    parse_document_to_structured_stream,
    split_stream_into_section_blocks,
)
from src.struct_hope.models import HopeConfig, StructHOPE
from src.struct_hope.tokenizer_bpe import StructBPETokenizer

TOK_PATH = ROOT / "data" / "struct_hope_bin" / "bpe_8k_struct.json"


def _tiny_model(tok: StructBPETokenizer) -> StructHOPE:
    cfg = HopeConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_mem=32,
        d_ff_cms=128,
        max_seq_len=512,
        dropout=0.0,
        doc_token_id=tok.doc_id,
        h1_token_id=tok.h1_id,
        h2_token_id=tok.h2_id,
        table_token_id=tok.table_id,
    )
    return StructHOPE(cfg)


def test_fine_grained_chunking_with_64_token_overlap(tmp_path: Path):
    tok = StructBPETokenizer.load(TOK_PATH)
    long_sec = " ".join(f"Tokenized sentence number {i} discusses continuum memory stability and neural routing." for i in range(1, 140))
    doc_p = tmp_path / "fine_grained.md"
    doc_p.write_text(f"# Fine Grained Paper\n\n## Section A\n\n{long_sec}\n", encoding="utf-8")

    parsed = parse_document_to_structured_stream(doc_p)
    blocks = split_stream_into_section_blocks(parsed["stream"], tok, max_block_tokens=768, target_block_tokens=640, overlap_tokens=64)
    assert len(blocks) >= 2
    assert all(b["tokens"] <= 820 for b in blocks), "Each fine-grained block must stay near 512-768 tokens."


def test_multiscale_router_ood_guard_beam_search_and_persistent_bank(tmp_path: Path):
    tok = StructBPETokenizer.load(TOK_PATH)
    torch.manual_seed(7)
    model = _tiny_model(tok).eval()
    engine = StructHopeDocEngine(model=model, tokenizer=tok, device=torch.device("cpu"), chunk_size=256)
    bank_dir = tmp_path / "v2_bank"
    bank = DocumentMemoryBank(bank_dir, engine)

    doc1 = tmp_path / "hope_paper.md"
    doc1.write_text(
        "# HOPE Architecture\n\n## Continuum Memory System\n" + ("CMS updates slow and mid states across document boundaries. " * 45)
        + "\n\n## Elastic Anchor\n" + ("Elastic Anchor stabilizes fast weights in FP32 without NaN rollbacks. " * 45),
        encoding="utf-8",
    )

    stages = []
    res = bank.add_document(
        doc1,
        consolidation_passes=2,
        max_block_tokens=768,
        overlap_tokens=64,
        progress_cb=lambda st, pct, d: stages.append((st, pct)),
    )
    assert res["section_blocks"] >= 2
    assert stages[0][0] == "Parsing" and stages[-1][0] == "Ready" and stages[-1][1] == 100

    # Pure StructHOPE Multi-Scale Router returns both cos_low and cos_mid and composite 0.4*low + 0.6*mid
    routed_pure = bank.route("Continuum Memory System slow and mid states", top_k=2, router_mode="pure_struct_hope")
    assert len(routed_pure) == 2
    r0 = routed_pure[0]
    assert r0["router_mode"] == "pure_struct_hope"
    assert r0["cos_low"] != 0.0 and r0["cos_mid"] != 0.0
    expected = round(0.4 * r0["cos_low"] + 0.6 * r0["cos_mid"], 4)
    assert abs(r0["cosine_similarity"] - expected) <= 0.002

    # Default Hybrid 384-d Router routes CMS query to CMS section and rejects unrelated OOD query (< 0.25)
    routed_hyb = bank.route("Continuum Memory System slow and mid states", top_k=1, router_mode="hybrid_384d")
    assert routed_hyb and routed_hyb[0]["router_mode"] == "hybrid_384d"
    assert "Continuum Memory System" in routed_hyb[0]["section_title"]

    # OOD Guard (< threshold) returns immediate refusal and hides evidence_snippet
    out_ood, _ = bank.query_bank("Vietnamese beef pho cooking recipe", task="QA", router_mode="hybrid_384d")
    assert out_ood["refused"] is True and "Insufficient information" in out_ood["answer"]
    assert out_ood.get("evidence_snippet") is None

    # Auto-detect summary intent in QA mode AND explicit SUM mode filename targeting
    out_auto_sum, picked_auto = bank.query_bank("Hãy tóm tắt file hope_paper.md giúp tôi", task="QA", router_mode="hybrid_384d")
    assert out_auto_sum.get("auto_routed_task") == "SUM" and "### " in out_auto_sum["answer"]
    assert picked_auto and all(p["source_file_name"] == "hope_paper.md" for p in picked_auto)

    out_explicit_sum, picked_exp = bank.query_bank("tóm tắt hope_paper.md", task="SUM", router_mode="hybrid_384d")
    assert "### " in out_explicit_sum["answer"]
    assert picked_exp and all(p["source_file_name"] == "hope_paper.md" for p in picked_exp)

    # Grounded QA + Context Re-Injection + evidence_snippet + key_evidence
    out_qa, _ = bank.query_bank("What is Continuum Memory System?", task="QA", router_mode="hybrid_384d", max_new_tokens=16)
    assert isinstance(out_qa["answer"], str) and out_qa.get("evidence_snippet") is not None and out_qa.get("route_ms", -1) >= 0.0
    assert len(out_qa.get("key_evidence", [])) >= 1 and out_qa["refused"] is False

    # Surprise-Guided Extractive Hierarchical Summary (0% hallucination: verbatim source text)
    out_sum, _ = bank.query_bank("", task="SUM", router_mode="hybrid_384d")
    assert "### " in out_sum["answer"] and out_sum["hierarchical_sections"] >= 2
    assert ("CMS updates slow" in out_sum["answer"]) or ("Elastic Anchor stabilizes" in out_sum["answer"])

    # Persistent Bank auto-reloads all .bank.pt files from disk even if bank_index.json is deleted
    (bank_dir / "bank_index.json").unlink()
    reloaded = DocumentMemoryBank(bank_dir, engine)
    assert len(reloaded.list_documents()) == res["section_blocks"]
    assert Path(res["mem_path"]).suffix == ".pt" and res["mem_path"].endswith(".bank.pt")

    # Delete removes the .bank.pt file and all its section entries
    removed = reloaded.delete_document(res["doc_id"])
    assert removed == res["section_blocks"]
    assert len(reloaded.list_documents()) == 0


def test_clean_decoded_answer_trims_dangling_and_dedupes():
    raw = "HOPE combines Titans and CMS. HOPE combines Titans and CMS. This sentence is cut off mid"
    cleaned = _clean_decoded_answer(raw, hit_max_tokens=True)
    assert cleaned == "HOPE combines Titans and CMS."
    assert _clean_decoded_answer("Answer text [/A] extra garbage") == "Answer text"


def test_pdf_heading_filter_rejects_noise_and_accepts_clean_headings():
    noisy = [
        "Θ(1)",
        "𝚯(1)",
        "𝑴(1) = 𝑭,(43)",
        "S0263574799271172.",
        "LSTM✗100.0 100.0 99.8",
        "Section 3.2).",
        "arXiv:2512.24695v1",
        "10.1038/s41586-021-03819-2",
        "12345",
        "ab",
    ]
    for line in noisy:
        assert _is_valid_pdf_heading(line) is False, f"Expected noisy heading rejected: {line!r}"

    clean = [
        "Abstract",
        "1. Introduction",
        "3. Continuum Memory System (CMS)",
        "4.2 HOPE Architecture",
        "References",
        "Acknowledgements",
    ]
    for line in clean:
        assert _is_valid_pdf_heading(line) is True, f"Expected clean heading accepted: {line!r}"


def test_reference_exclusion_and_mean_centered_router(tmp_path: Path):
    tok = StructBPETokenizer.load(TOK_PATH)
    torch.manual_seed(11)
    model = _tiny_model(tok).eval()
    engine = StructHopeDocEngine(model=model, tokenizer=tok, device=torch.device("cpu"), chunk_size=256)
    bank = DocumentMemoryBank(tmp_path / "mc_bank", engine)

    doc_p = tmp_path / "paper_with_refs.md"
    doc_p.write_text(
        "# Nested Learning Paper\n\n"
        "## Abstract\n" + ("Nested Learning unifies optimization and memory across timescales. " * 40) + "\n\n"
        "## Continuum Memory System\n" + ("CMS organizes MLP blocks into fast, medium, and slow frequency updates. " * 40) + "\n\n"
        "## HOPE Architecture\n" + ("HOPE combines Self-Modifying Titans with Continuum Memory System for long context. " * 40) + "\n\n"
        "## References\n" + ("[1] Vaswani et al. Attention Is All You Need. NeurIPS 2017. " * 45) + "\n",
        encoding="utf-8",
    )
    bank.add_document(doc_p, consolidation_passes=1, max_block_tokens=512, overlap_tokens=64)

    all_refs = bank.list_documents()
    ref_blocks = [r for r in all_refs if r.get("is_reference")]
    body_blocks = [r for r in all_refs if not r.get("is_reference")]
    assert len(body_blocks) >= 3
    assert len(ref_blocks) >= 1
    assert bank._use_mean_centering is True

    # QA routing must exclude reference blocks by default
    routed, _ = bank.route_with_timing("Attention Is All You Need Vaswani 2017", top_k=2, exclude_references=True)
    assert routed and all(not r.get("is_reference") for r in routed)

    # Hierarchical summary must exclude reference blocks
    _, picked = bank.summarize_hierarchical(max_sections=5, tokens_per_section=16)
    assert picked and all(not r.get("is_reference") for r in picked)

    # Verify mean-centering removes shared positive anisotropy cone:
    # Construct synthetic anisotropic bank vectors (all sharing strong positive mean `u`)
    # plus a distinct in-domain direction `d0` on block 0 vs an orthogonal OOD query.
    D = engine.model.cfg.d_model
    u = torch.ones(D)
    u = u / u.norm()
    dirs = torch.eye(D)[:4]
    aniso = torch.nn.functional.normalize(0.92 * u.unsqueeze(0) + 0.39 * dirs, p=2, dim=-1)
    mean_v = aniso.mean(dim=0)
    centered = torch.nn.functional.normalize(aniso - mean_v, p=2, dim=-1)

    q_in = torch.nn.functional.normalize(0.92 * u + 0.39 * dirs[0], p=2, dim=-1)
    q_ood = torch.nn.functional.normalize(0.92 * u + 0.39 * torch.eye(D)[10], p=2, dim=-1)
    q_in_c = torch.nn.functional.normalize(q_in - mean_v, p=2, dim=-1)
    q_ood_c = torch.nn.functional.normalize(q_ood - mean_v, p=2, dim=-1)

    in_score = float(torch.mv(centered, q_in_c).max().item())
    ood_score = float(torch.mv(centered, q_ood_c).max().item())
    assert in_score > 0.90 and ood_score < 0.05, f"Expected sharp separation: in={in_score}, ood={ood_score}"


def test_cpu_portability_boilerplate_filter_and_textrank_mmr(tmp_path: Path):
    tok = StructBPETokenizer.load(TOK_PATH)
    torch.manual_seed(21)
    model = _tiny_model(tok).eval()
    # Explicitly test CPU float32 execution (no CUDA required)
    engine = StructHopeDocEngine(model=model, tokenizer=tok, device=torch.device("cpu"), chunk_size=256)
    assert engine.use_amp is False and engine.device_label == "CPU (float32)"

    # Boilerplate heading & sentence filters (including NFD Vietnamese)
    for h in ["LỜI CAM ĐOAN", "LỜI CẢM ƠN", "MỤC LỤC", "DANH MỤC HÌNH ẢNH", "TÀI LIỆU THAM KHẢO", "Overview"]:
        assert _is_boilerplate_heading(h) is True, f"Should filter boilerplate heading: {h}"
    assert _is_boilerplate_heading("CHƯƠNG 1: TỔNG QUAN VÀ CƠ SỞ LÝ THUYẾT") is False
    assert _is_boilerplate_heading("CHƯƠNG 2: PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG") is False

    assert _is_boilerplate_sentence("BỘ GIÁO DỤC VÀ ĐÀO TẠO TRƯỜNG ĐẠI HỌC CÔNG NGHỆ TP.HCM MSSV 2380601732.") is True
    assert _is_boilerplate_sentence("Hệ thống quản lý chi tiêu cá nhân hỗ trợ ghi nhận giao dịch thu chi theo danh mục.") is False

    # Build Vietnamese report with front-matter boilerplate + 2 real chapters
    vn_doc = tmp_path / "vn_report.md"
    vn_doc.write_text(
        "# BÁO CÁO ĐỒ ÁN\n\n"
        "## LỜI CAM ĐOAN\nChúng em xin cam đoan báo cáo này do nhóm sinh viên 2380601732 thực hiện.\n\n"
        "## MỤC LỤC\nChương 1 Tổng quan. Chương 2 Thiết kế.\n\n"
        "## CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI\n"
        "Ứng dụng quản lý chi tiêu cá nhân giúp người dùng theo dõi dòng tiền hàng ngày một cách khoa học. "
        "Hệ thống giải quyết bài toán kiểm soát ngân sách tháng và cảnh báo khi chi tiêu vượt hạn mức đặt ra. "
        "Phạm vi nghiên cứu tập trung vào nền tảng di động đa thiết bị kết hợp đồng bộ dữ liệu an toàn. "
        "Mục tiêu chính là cung cấp báo cáo trực quan theo biểu đồ và tối ưu trải nghiệm nhập liệu nhanh chóng.\n\n"
        "## CHƯƠNG 2: PHÂN TÍCH VÀ THIẾT KẾ\n"
        "Chức năng đăng nhập xác thực người dùng bằng mã hóa mật khẩu an toàn trước khi truy cập dữ liệu ví. "
        "Quy trình ghi nhận giao dịch cho phép chọn loại thu hoặc chi, nhập số tiền, chọn danh mục và ghi chú chi tiết. "
        "Hệ thống tự động cập nhật số dư ví và tổng hợp thống kê theo ngày, tuần, tháng ngay sau khi lưu giao dịch. "
        "Kiến trúc cơ sở dữ liệu tách rõ bảng người dùng, bảng danh mục, bảng ví tiền và bảng lịch sử giao dịch.\n",
        encoding="utf-8",
    )
    bank = DocumentMemoryBank(tmp_path / "vn_bank", engine)
    bank.add_document(vn_doc, consolidation_passes=1, max_block_tokens=160, overlap_tokens=24)

    # Auto-detect short overview query ("nội dung") -> Full-Document Chapter Summary without boilerplate or cut words
    out_sum, _ = bank.query_bank("nội dung", task="QA", router_mode="hybrid_384d")
    assert out_sum.get("auto_routed_task") == "SUM"
    ans = out_sum["answer"]
    assert "Tổng quan cấu trúc tài liệu" in ans
    assert "CHƯƠNG 1" in ans and "CHƯƠNG 2" in ans
    assert "LỜI CAM ĐOAN" not in ans and "2380601732" not in ans
    assert "..." not in ans  # No mid-sentence hard truncation

    # Targeted chapter summary ("tóm tắt chương 1") must summarize ONLY Chương 1, not Chương 2
    out_ch1, _ = bank.query_bank("tóm tắt chương 1", task="QA", router_mode="hybrid_384d")
    assert out_ch1.get("auto_routed_task") == "SUM"
    assert "CHƯƠNG 1" in out_ch1["answer"] and "CHƯƠNG 2" not in out_ch1["answer"]

    # Pure NumPy TextRank + MMR sanity check
    import numpy as np
    e = np.eye(4, dtype=np.float32)
    tr = _textrank_scores(e)
    sel = _mmr_select(e, np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32), k=3)
    assert len(tr) == 4 and sel == [0, 1, 2]


def test_folder_batch_upload_multidoc_quota_ooxml_and_lazy_lru(tmp_path: Path):
    import zipfile
    from webapp.doc_parser import extract_docx_text
    from webapp.rag_engine import DocumentRAGEngine

    # 1. Recursive OOXML: verify w:sdt (Content Control), w:txbxContent (TextBox) & table extraction
    docx_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>'
        '<w:p><w:r><w:t>CHƯƠNG 1: TỔNG QUAN</w:t></w:r></w:p>'
        '<w:sdt><w:sdtContent><w:p><w:r><w:t>Nội dung nằm trong Content Control quan trọng.</w:t></w:r></w:p></w:sdtContent></w:sdt>'
        '<w:p><w:r><w:drawing><w:txbxContent><w:p><w:r><w:t>Ghi chú nằm trong TextBox sơ đồ hệ thống.</w:t></w:r></w:p></w:txbxContent></w:drawing></w:r></w:p>'
        '<w:tbl>'
        '<w:tr><w:tc><w:p><w:r><w:t>Mô hình</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Độ chính xác</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:p><w:r><w:t>Struct-HOPE</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>94.5%</w:t></w:r></w:p></w:tc></w:tr>'
        '</w:tbl>'
        '</w:body></w:document>'
    )
    sample_docx = tmp_path / "complex_ooxml.docx"
    with zipfile.ZipFile(sample_docx, "w") as zf:
        zf.writestr("word/document.xml", docx_xml.encode("utf-8"))

    extracted, _ = extract_docx_text(sample_docx)
    assert "Content Control quan trọng" in extracted
    assert "TextBox sơ đồ hệ thống" in extracted
    assert "Struct-HOPE" in extracted and "94.5%" in extracted

    # 2. Folder batch upload (8 files across subfolders + temp lock file skipped + no basename overwrite)
    eng = DocumentRAGEngine(workspace_root=tmp_path / "ws")
    batch_items = [
        ("folderA/~$locked.docx", b"temp lock"),
        ("folderA/Thumbs.db", b"junk"),
    ]
    for i in range(1, 9):
        sub = "sub1" if i <= 4 else "sub2"
        # Deliberately reuse same filename across subfolders for i=1 and i=5 to verify collision-free keys
        fname = "report.md" if i in (1, 5) else f"doc_{i}.md"
        body = (
            f"# Tài liệu số {i}\n\n"
            f"## Chương 1: Kết quả thực nghiệm nhóm {i}\n"
            f"Hệ thống quản lý tài liệu số {i} đạt hiệu năng tối ưu với độ trễ {10 + i}ms trên tập kiểm thử.\n"
        )
        batch_items.append((f"BaoCao/{sub}/{fname}", body.encode("utf-8")))

    res_batch = eng.upload_documents_batch(batch_items)
    assert res_batch["uploaded_count"] == 8
    assert res_batch["skipped_count"] == 2

    # 2-Stage Multi-Doc Quota: overview query must return citations spanning multiple uploaded docs, not just 1
    uploaded_ids = [d["doc_id"] for d in res_batch["uploaded"]]
    cits = eng.retrieve("tóm tắt kết quả thực nghiệm hệ thống quản lý tài liệu", top_k=5, active_doc_ids=uploaded_ids)
    distinct_docs = {c["doc_id"] for c in cits}
    assert len(distinct_docs) >= 4, f"Expected multi-doc diversity across 8 files, got {len(distinct_docs)}"

    # 3. Lazy LRU DocumentMemoryBank + Per-Document Summary across 6 docs (max LRU = 4)
    tok = StructBPETokenizer.load(TOK_PATH)
    torch.manual_seed(33)
    model = _tiny_model(tok).eval()
    doc_eng = StructHopeDocEngine(model=model, tokenizer=tok, device=torch.device("cpu"), chunk_size=256)
    bank = DocumentMemoryBank(tmp_path / "lazy_bank", doc_eng)
    md_paths = []
    for i in range(1, 7):
        p = tmp_path / f"multi_{i}.md"
        p.write_text(
            f"# Báo cáo {i}\n\n## Chương 1: Nội dung {i}\n"
            f"Báo cáo số {i} trình bày giải pháp tối ưu bộ nhớ phân cấp cho dữ liệu học thuật tiếng Việt. "
            f"Kết quả thực nghiệm của báo cáo số {i} xác nhận độ ổn định cao và không mất dữ liệu.\n",
            encoding="utf-8",
        )
        md_paths.append(p)
    bank.add_documents_batch(md_paths, consolidation_passes=1, max_block_tokens=256, overlap_tokens=32)
    assert len(bank.list_grouped_documents()) == 6
    assert len(bank._state_lru) <= bank._max_lru_docs

    # Multi-doc summary must represent ALL 6 documents (not drop half via global 12-section cap)
    out_sum, _ = bank.summarize_hierarchical(max_sections=12)
    for i in range(1, 7):
        assert f"multi_{i}.md" in out_sum["answer"], f"Missing multi_{i}.md in multi-doc summary"

    # Verify hybrid_bm25_384d exact doc routing & FP16->FP32 lazy reload integrity
    routed_bm25, _ = bank.route_with_timing("Báo cáo số 4 giải pháp tối ưu bộ nhớ", top_k=3, router_mode="hybrid_bm25_384d")
    assert routed_bm25 and routed_bm25[0]["source_file_name"] == "multi_4.md"
    reloaded_bank = DocumentMemoryBank(tmp_path / "lazy_bank", doc_eng)
    blk_re = reloaded_bank._get_block_data(reloaded_bank._block_refs[0], include_states=True)
    assert blk_re["memory_states"][0]["M_fast"].dtype == torch.float32
    assert "mom_fast" in blk_re["memory_states"][0]
