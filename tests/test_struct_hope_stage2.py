"""Unit tests for Stage 2 SFT Answer-Only Loss Masking, eta_scale parity, Macro Router, Grounded Decoding, and SQuAD EM."""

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
    _apply_no_repeat_ngram_mask,
    parse_document_to_structured_stream,
    split_stream_into_section_blocks,
)
from src.struct_hope.evaluator import compute_exact_match
from src.struct_hope.models import HopeConfig, StructHOPE
from src.struct_hope.sft_dataset import encode_sft_sample, iter_sample_chunks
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


def test_answer_only_loss_masking_and_multichunk_streaming():
    tok = StructBPETokenizer.load(TOK_PATH)
    long_doc = "[DOC]\n[H1] Nested Learning\n" + ("[PARA] Continuum memory updates across multiple timescales. " * 90) + "\n[/DOC]"
    x_ids, y_ids = encode_sft_sample(tok, long_doc, "QA", "Continuum memory updates across timescales.", question="How does CMS update?")

    assert len(x_ids) == len(y_ids) and len(x_ids) > 512
    assert y_ids[-1] == tok.eos_id, "Final target token MUST be <EOS>."

    # Find exact transition from -100 to real answer tokens
    first_loss_idx = next(i for i, t in enumerate(y_ids) if t != -100)
    assert all(t == -100 for t in y_ids[:first_loss_idx])
    assert all(t != -100 for t in y_ids[first_loss_idx:])
    assert x_ids[first_loss_idx] == tok.a_id, "Loss MUST begin immediately after special token [A]."

    chunks = list(iter_sample_chunks(x_ids, y_ids, chunk_size=512))
    assert len(chunks) >= 2
    assert chunks[0][2] is False, "Prefix [DOC] chunk must be masked (has_loss=False)."
    assert chunks[-1][2] is True, "Final answer chunk must carry loss tokens."


def test_eta_scale_backward_compatibility():
    tok = StructBPETokenizer.load(TOK_PATH)
    torch.manual_seed(0)
    model = _tiny_model(tok).eval()
    x = torch.randint(0, tok.vocab_size, (1, 32), dtype=torch.long)
    st0 = model.init_memory_states(1, torch.device("cpu"))

    with torch.no_grad():
        logits_def, _, st_def = model(x, memory_states=st0)
        logits_one, _, st_one = model(x, memory_states=st0, eta_scale=1.0)
        _, _, st_half = model(x, memory_states=st0, eta_scale=0.5)

    assert torch.equal(logits_def, logits_one)
    assert torch.equal(st_def[0]["M_fast"], st_one[0]["M_fast"])
    assert not torch.allclose(st_def[0]["M_fast"], st_half[0]["M_fast"])


def test_universal_parser_2pass_memory_bank_and_macro_router(tmp_path: Path):
    tok = StructBPETokenizer.load(TOK_PATH)
    torch.manual_seed(1)
    model = _tiny_model(tok).eval()
    engine = StructHopeDocEngine(model=model, tokenizer=tok, device=torch.device("cpu"), chunk_size=128)
    bank = DocumentMemoryBank(tmp_path / "mem_bank", engine)

    doc1 = tmp_path / "elastic_anchor.md"
    doc1.write_text("# Elastic Anchor\n\n## Method\nElastic Anchor stabilizes fast-weight norms in FP32.\n", encoding="utf-8")
    doc2 = tmp_path / "cms_routing.txt"
    doc2.write_text("# CMS Routing\n\n## Levels\nST-CMS triggers updates at H1, H2, and TABLE boundaries.\n", encoding="utf-8")

    parsed = parse_document_to_structured_stream(doc1)
    assert parsed["stats"]["h1_count"] >= 1 and parsed["stats"]["h2_count"] >= 1

    e1 = bank.add_document(doc1, consolidation_passes=2)
    e2 = bank.add_document(doc2, consolidation_passes=2)
    assert Path(e1["mem_path"]).exists() and e1["consolidation_passes"] == 2
    assert len(bank.list_documents()) == 2

    # Top-1 direct load & verify non-zero s_low Cosine Similarity (fixes cos=0.0 bug)
    st_top1, routed1 = bank.route_and_load("Elastic Anchor fast-weight norms", top_k=1)
    assert len(routed1) == 1 and len(st_top1) == 2
    assert routed1[0]["cosine_similarity"] != 0.0, "Macro Router s_low cosine similarity must be non-zero."

    # Top-2 sequential consolidation (eta_scale = 0.5, never weight averaging)
    st_top2, routed2 = bank.route_and_load("Compare Elastic Anchor and CMS Routing", top_k=2)
    assert len(routed2) == 2 and len(st_top2) == 2


def test_section_level_memory_bank_over_2500_tokens(tmp_path: Path):
    tok = StructBPETokenizer.load(TOK_PATH)
    torch.manual_seed(3)
    model = _tiny_model(tok).eval()
    engine = StructHopeDocEngine(model=model, tokenizer=tok, device=torch.device("cpu"), chunk_size=256)
    bank = DocumentMemoryBank(tmp_path / "sec_bank", engine)

    # Create a > 2,500-token structured document with distinct [H2] sections
    sections = []
    for i in range(1, 7):
        body = (f"Section {i} analyzes multi-timescale associative memory update step {i} and elastic anchoring stability. " * 45)
        sections.append(f"## Section {i}: Memory Dynamics\n\n{body}\n")
    big_doc = tmp_path / "big_paper.md"
    big_doc.write_text("# Big Nested Learning Paper\n\n" + "\n".join(sections), encoding="utf-8")

    parsed = parse_document_to_structured_stream(big_doc)
    blocks = split_stream_into_section_blocks(parsed["stream"], tok, max_block_tokens=2500, target_block_tokens=1800)
    assert len(blocks) >= 2, "Document > 2,500 tokens must be partitioned into >= 2 section blocks."

    res = bank.add_document(big_doc, consolidation_passes=2, max_block_tokens=2500)
    assert res["section_blocks"] == len(blocks)
    assert len(bank.list_documents()) == len(blocks)

    routed = bank.route("multi-timescale associative memory update", top_k=2)
    assert len(routed) == 2 and all(r["cosine_similarity"] != 0.0 for r in routed)

    # Verify OOD cosine threshold refusal gate triggers immediately when best_cos < threshold
    out_ood, _ = bank.query_bank("Completely unrelated query", task="QA", min_cos_threshold=1.5)
    assert out_ood["refused"] is True and "Insufficient information" in out_ood["answer"] and ("score=" in out_ood["answer"] or "router_cos=" in out_ood["answer"])


def test_grounded_decoding_ngram_block_and_refusal_guard():
    tok = StructBPETokenizer.load(TOK_PATH)
    # 1. Verify no_repeat_ngram_size=3 strictly blocks completing a repeated 3-gram
    logits = torch.zeros(32, dtype=torch.float32)
    masked = _apply_no_repeat_ngram_mask(logits, [5, 6, 7, 5, 6], ngram_size=3)
    assert masked[7].item() == -float("inf") and masked[8].item() == 0.0

    # 2. Verify confidence-based refusal guard triggers when confidence < threshold
    torch.manual_seed(2)
    model = _tiny_model(tok).eval()
    engine = StructHopeDocEngine(model=model, tokenizer=tok, device=torch.device("cpu"), chunk_size=128)
    st = model.init_memory_states(1, torch.device("cpu"))
    out = engine.answer_question("What is the capital of Mars?", st, max_new_tokens=16, confidence_threshold=0.999)
    assert out["refused"] is True and "Insufficient information" in out["answer"]


def test_exact_match_squad_strict_no_substring():
    assert compute_exact_match("The Paris.", "paris") == 1.0
    assert compute_exact_match("Paris is the capital of France", "Paris") == 0.0
    assert compute_exact_match("29.087", "29.087") == 1.0
    assert compute_exact_match("Val PPL is 29.087", "29.087") == 0.0
