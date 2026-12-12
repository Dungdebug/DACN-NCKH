"""Unit tests for BaselineHOPE, StructHOPE, BPE tokenizer, docx 2-phase engine, and 20M milestones."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.struct_hope.evaluator import compute_exact_match
from src.struct_hope.models import BaselineHOPE, HopeConfig, StructHOPE, build_model, detach_memory_states
from src.struct_hope.tokenizer_bpe import (
    STRUCT_SPECIAL_TOKENS,
    StructBPETokenizer,
    markdown_to_structured_stream,
    measure_compression_ratio,
)
from src.struct_hope.trainer import TrainConfig, run_training


def test_parameter_parity_and_fp32_states():
    cfg_b = HopeConfig(vocab_size=8192, d_model=384, n_heads=6, n_layers=6, d_ff_cms=512, d_mem=128)
    cfg_s = HopeConfig(vocab_size=8192, d_model=384, n_heads=6, n_layers=6, d_ff_cms=512, d_mem=128)
    base, prop = BaselineHOPE(cfg_b), StructHOPE(cfg_s)
    pb, pp = base.count_parameters(), prop.count_parameters()
    assert 12_000_000 <= pb["total"] <= 22_000_000
    assert abs(pb["total"] - pp["total"]) / pb["total"] < 0.0001
    assert base.blocks[0].dgd.use_elastic_anchor is False
    assert prop.blocks[0].dgd.use_elastic_anchor is True
    assert base.blocks[0].dgd.w_q.weight.requires_grad is True
    assert prop.blocks[0].dgd.w_q.weight.requires_grad is False

    x = torch.randint(12, 250, (2, 32))
    y = torch.randint(12, 250, (2, 32))
    _, loss, states = StructHOPE(HopeConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=2, d_ff_cms=128, d_mem=32, max_seq_len=64))(x, targets=y)
    assert loss is not None and torch.isfinite(loss)
    assert all(
        st["M_fast"].dtype == torch.float32
        and st["M_slow"].dtype == torch.float32
        and st["mom_fast"].dtype == torch.float32
        and st["mom_slow"].dtype == torch.float32
        for st in states
    )
    assert all(st["M_fast"].requires_grad is False and st["mom_fast"].requires_grad is False for st in detach_memory_states(states))
    assert compute_exact_match("The Paris", "paris") == 1.0
    assert compute_exact_match("Paris is the capital of France", "Paris") == 0.0


def test_docx_2phase_and_milestone_checkpoint(tmp_path: Path):
    from docx import Document as DocxBuilder
    from src.struct_hope.docx_inference import StructHopeDocEngine, parse_docx_to_structured_stream

    docx_p = tmp_path / "demo.docx"
    d = DocxBuilder()
    d.add_heading("Struct-HOPE", level=1)
    d.add_paragraph("Structure-triggered memory.")
    d.add_heading("Results", level=2)
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text = "Model"
    t.cell(1, 0).text = "Struct-HOPE"
    d.save(str(docx_p))

    parsed = parse_docx_to_structured_stream(docx_p)
    assert all(tag in parsed["stream"] for tag in ("[DOC]", "[H1]", "[H2]", "[PARA]", "[TABLE]", "[/DOC]"))

    tok = StructBPETokenizer.train_from_iterator([parsed["stream"]] * 10, vocab_size=300, min_frequency=1)
    comp = measure_compression_ratio(tok)
    assert comp["english"]["tokens_per_word"] > 0 and comp["vietnamese"]["tokens_per_word"] > 0

    cfg = HopeConfig(vocab_size=tok.vocab_size, d_model=32, n_heads=2, n_layers=1, d_ff_cms=64, d_mem=16, max_seq_len=64)
    model = StructHOPE(cfg)
    eng = StructHopeDocEngine(model, tok, device=torch.device("cpu"), chunk_size=32)
    mem_p = tmp_path / "demo.mem.pt"
    _, info = eng.ingest_docx(docx_p, save_memory_path=mem_p)
    assert mem_p.exists() and info["tokens_ingested"] > 0
    st, _ = eng.load_memory_state(mem_p)
    assert isinstance(eng.answer_question("What model?", st, max_new_tokens=8)["answer"], str)

    bin_p = tmp_path / "tiny.bin"
    bin_p.write_bytes(np.random.randint(12, 200, size=2048, dtype=np.uint16).tobytes())
    out_dir = tmp_path / "ckpt"
    run_training(
        model,
        cfg,
        TrainConfig(
            arch="struct_hope",
            train_bin=str(bin_p),
            val_bin=str(bin_p),
            output_dir=str(out_dir),
            log_jsonl=str(tmp_path / "log.jsonl"),
            max_steps=4,
            micro_batch_size=2,
            grad_accum_steps=2,
            chunk_size=16,
            tbptt_chunks=2,
            eval_interval_steps=4,
            milestone_tokens=(128,),
        ),
        smoke_test_only=False,
    )
    assert (out_dir / "checkpoint_128.pt").exists()
