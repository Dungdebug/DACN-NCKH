"""
Paper Experiments on Continuum Memory System (CMS) Levels, Lowest Frequency & Long-Context QA/NIAH.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
- Section 9.1 & Figure 7 (pages 34–36): Effect of Memory Levels (1, 2, 3, 4) and Lowest Frequency
  on MK-NIAH (RULER), LongHealth, and QASPER perplexity.
- Section 7.3 (pages 29–30): Ad-hoc Level Stacking on Pre-Trained Models (SmolLM2-135M / Llama-3).
"""

from typing import Dict, Any, List, Optional
import math
import random
import torch
import torch.nn.functional as F

from nested_learning.configs import ReproductionPreset
from nested_learning.hope.pretrained import PretrainedCMSLanguageModel
from nested_learning.hope.model import HOPELanguageModel


def _build_qasper_style_documents() -> List[str]:
    """Multi-paragraph NLP research documents with repeated technical terms across sections."""
    return [
        (
            "Title: Nested Optimization in Continual Sequence Models\n"
            "Section 1 Introduction: Nested learning models deep neural architectures and gradient-based "
            "optimizers as multi-level associative memory systems, where each component compresses its own "
            "context flow at a distinct update frequency. Conventional transformers operate at two extreme "
            "frequencies: infinite frequency in attention and zero post-training frequency in feed-forward layers.\n"
            "Section 2 Methodology: By introducing the Continuum Memory System (CMS), feed-forward blocks are "
            "decomposed into a spectrum of multi-timescale MLP modules updated every C^(l) tokens via accumulated "
            "next-token prediction gradients. High-frequency blocks adapt rapidly to local context, whereas "
            "low-frequency blocks preserve persistent abstract knowledge across long documents.\n"
            "Section 3 Findings: Across RULER MK-NIAH, LongHealth clinical records, and QASPER research papers, "
            "adding continuum memory levels consistently lowers perplexity on nested learning and multi-timescale "
            "MLP modules while improving key-value recall."
        ),
        (
            "Title: Self-Referential Fast Weight Architectures\n"
            "Section 1 Background: Fast weight programmers map input sequences into matrix-valued associative "
            "states updated online. Standard linear attention employs a Hebbian outer-product rule, whereas "
            "DeltaNet replaces dot-product similarity with L2 regression to prevent memory capacity overflow.\n"
            "Section 2 Self-Modification: Deep Self-Referential Titans generalizes fast weights by allowing "
            "key, value, query, learning-rate, and retention-gate memories to generate their own target values "
            "v_hat = M_{t-1}(v_t) and update via Delta Gradient Descent with adaptive input-outer-product decay.\n"
            "Section 3 Conclusion: Combining Deep Self-Referential Titans with Continuum Memory System yields "
            "the HOPE neural learning module, achieving lower perplexity on self-referential fast weights."
        ),
    ]


def _build_mkniah_samples(num_samples: int = 6, num_keys: int = 4, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    entities = ["zephyr", "kronos", "helios", "aurora", "vortex", "quasar", "pulsar", "solaris"]
    fillers = [
        "Astronomical telemetry logs record continuous background flux across deep space sectors.",
        "Spectroscopic calibration confirms stable interferometer phase alignment during observation.",
        "Thermal regulation subsystems maintain cryogenic sensor equilibrium under solar radiation.",
        "Orbital ephemeris tables are updated periodically from distributed ground tracking stations.",
    ]
    samples = []
    for idx in range(num_samples):
        chosen = rng.sample(entities, num_keys)
        pairs = {k: str(rng.randint(1000, 9999)) for k in chosen}
        queried = rng.choice(chosen)
        parts = []
        for i, (k, v) in enumerate(pairs.items()):
            parts.append(fillers[i % len(fillers)])
            parts.append(f"Registry record: the passkey assigned to {k} is {v}.")
        parts.extend(fillers)
        # Repeat needle reinforcement to mimic multi-mention long context
        parts.append(f"Verification summary: remember that the passkey assigned to {queried} is ")
        prompt = " ".join(parts)
        samples.append({
            "idx": idx,
            "prompt": prompt,
            "target_str": pairs[queried],
            "expected_code": pairs[queried],
        })
    return samples


def run_cms_levels_experiment(
    preset: ReproductionPreset,
    use_pretrained: bool = True,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates the effect of CMS memory levels (1 = ICL baseline vs. 2, 3, 4 levels)
    and lowest frequency chunk sizes (Figure 7 of arXiv:2512.24695v1).
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pcfg = preset.pretrained_cms

    if use_pretrained:
        # Pre-flight VRAM check for paper_exact multi-billion models
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        else:
            vram_gb = 0.0

        if pcfg.min_recommended_vram_gb > max(vram_gb, 4.5) and dev == "cuda":
            return {
                "status": "skipped_insufficient_vram",
                "preset": preset.name,
                "requested_model": pcfg.model_name_or_path,
                "detected_vram_gb": round(vram_gb, 2),
                "required_vram_gb": pcfg.min_recommended_vram_gb,
                "message": (
                    f"Preset '{preset.name}' yêu cầu >= {pcfg.min_recommended_vram_gb} GB VRAM cho "
                    f"'{pcfg.model_name_or_path}', nhưng máy hiện có {vram_gb:.2f} GB VRAM. "
                    f"Hãy chọn phương án 'small_gpu' để chạy trực tiếp trên máy này, hoặc chạy trên máy chủ GPU lớn."
                ),
            }

        docs = _build_qasper_style_documents()
        niah_samples = _build_mkniah_samples(num_samples=4)
        records = []

        # Test Levels 1 (ICL: lr=0), 2, 3, 4 at primary lowest_freq_chunk
        lowest_chunk = pcfg.lowest_freq_chunks[0]
        for n_levels in pcfg.memory_levels_to_test:
            is_icl = (n_levels == 1)
            lr_val = 0.0 if is_icl else pcfg.cms_base_lr

            model = PretrainedCMSLanguageModel(
                model_name_or_path=pcfg.model_name_or_path,
                num_levels=n_levels,
                lowest_freq_chunk=lowest_chunk,
                base_lr=lr_val,
                cms_variant=pcfg.cms_variant,
                adapted_layers="top_half",
                device=dev,
            )

            # 1. QASPER-style full-document streaming perplexity (Figure 7 Right)
            doc_ppls = []
            for doc in docs:
                ids = model.tokenizer(doc, return_tensors="pt").input_ids
                res = model.stream_context_online(
                    ids,
                    step_chunk_size=min(16, lowest_chunk // max(1, 2 ** (n_levels - 1))),
                    update_cms=(not is_icl),
                    reset_before=True,
                )
                doc_ppls.append(res["perplexity"])

            # 2. MK-NIAH target probability & recall (Figure 7 Left)
            niah_probs = []
            niah_hits = 0
            for samp in niah_samples:
                p_ids = model.tokenizer(samp["prompt"].rstrip(), return_tensors="pt").input_ids.to(model.device_obj)
                code_ids = model.tokenizer.encode(" " + samp["expected_code"], add_special_tokens=False)
                # Find first non-whitespace token of the passkey
                tgt_id = code_ids[0]
                for cid in code_ids:
                    if len(model.tokenizer.decode([cid]).strip()) > 0:
                        tgt_id = cid
                        break
                # If tokenizer split leading space into its own token, append space token to prompt
                if tgt_id != code_ids[0]:
                    sp_tensor = torch.tensor([[code_ids[0]]], device=model.device_obj, dtype=p_ids.dtype)
                    p_ids = torch.cat([p_ids, sp_tensor], dim=1)
                stream_out = model.stream_context_online(
                    p_ids,
                    step_chunk_size=16,
                    update_cms=(not is_icl),
                    reset_before=True,
                    flush_remainder=(not is_icl),
                )
                with torch.no_grad():
                    logits, _, _ = model.forward(p_ids)
                    probs = F.softmax(logits[0, -1, :].float(), dim=-1)
                    niah_probs.append(float(probs[tgt_id].item()))
                    pred_tok = model.tokenizer.decode([int(probs.argmax().item())])
                    if samp["expected_code"].startswith(pred_tok.strip()) and len(pred_tok.strip()) > 0:
                        niah_hits += 1

            model.reset_memories()
            records.append({
                "memory_levels": n_levels,
                "mode": "ICL Baseline (Section 7.3 eta=0)" if is_icl else f"Hope-Attention ({n_levels}-level CMS)",
                "lowest_freq_chunk": lowest_chunk,
                "chunk_schedule": model.get_cms_modules()[0].chunk_sizes,
                "qasper_perplexity": round(sum(doc_ppls) / len(doc_ppls), 4),
                "mkniah_target_prob": round(sum(niah_probs) / len(niah_probs), 6),
                "mkniah_prefix_acc_pct": round(100.0 * niah_hits / len(niah_samples), 2),
            })

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return {
            "status": "completed",
            "preset": preset.name,
            "backbone": pcfg.model_name_or_path,
            "results_by_level": records,
        }

    # Scratch Hope-Attention fallback (no internet / HuggingFace download needed)
    scfg = preset.scratch_hope
    records = []
    torch.manual_seed(42)
    # Create a structured repeating token sequence so online CMS compression reduces perplexity
    pattern = torch.randint(10, scfg.vocab_size, (1, 32))
    long_seq = pattern.repeat(1, 6)  # (1, 192)

    for n_levels in [1, 2, 3, 4]:
        torch.manual_seed(42)
        is_icl = (n_levels == 1)
        model = HOPELanguageModel(
            vocab_size=scfg.vocab_size,
            d_model=scfg.d_model,
            n_layers=scfg.n_layers,
            n_heads=scfg.n_heads,
            d_ff=scfg.d_ff,
            architecture="hope_attention",
            cms_num_levels=n_levels,
            cms_lowest_freq_chunk=scfg.cms_lowest_freq_chunk,
            cms_base_lr=0.0 if is_icl else 0.02,
            cms_variant="independent",
        ).to(dev)
        out = model.stream_sequence_online(
            long_seq.to(dev),
            step_chunk_size=8,
            update_cms=(not is_icl),
            reset_before=True,
        )
        records.append({
            "memory_levels": n_levels,
            "perplexity": round(out["perplexity"], 4),
            "avg_loss": round(out["avg_loss"], 4),
        })
    return {
        "status": "completed_scratch",
        "preset": preset.name,
        "results_by_level": records,
    }
