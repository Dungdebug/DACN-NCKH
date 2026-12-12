"""
Paper Experiments on Section 9.1: Continual Learning & Multi-Level CMS In-Context Learning.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
1. Figure 6 (Section 9.1, pages 33–34): Class-Incremental Learning on CLINC (150 classes),
   Banking (77 classes), and DBpedia (70 classes) comparing ICL, EWC, InCA, and HOPE (CMS).
2. Figure 7 (Section 9.1, pages 34–36): Effect of Memory Levels (1, 2, 3, 4) and Lowest Frequency
   (512, 2K, 8K / scaled) on (Left) MK-NIAH (RULER), (Middle) LongHealth, and (Right) QASPER,
   comparing ICL, DuoAttention, and Hope-Attention across all lowest frequencies.
3. Figure 8 (Section 9.1, pages 35–36): Continual Translation of a Novel Language (CTNL) —
   MTOB (Kalamang -> English) & Manchu -> English measured by ChrF in Single-Language (Red)
   vs. Sequential Continual Learning (Blue) setups across ICL, Hope-1, Hope-2, and Hope-3.
"""

from typing import Dict, Any, List, Optional, Tuple
from collections import Counter
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from nested_learning.configs import ReproductionPreset
from nested_learning.cms import ContinuumMemorySystem
from nested_learning.hope.pretrained import PretrainedCMSLanguageModel
from nested_learning.hope.model import HOPELanguageModel
from nested_learning.hope.baselines import EWCRegularizer, InCAExternalLearner
from nested_learning.metrics import bootstrap_ci_95, compute_continual_forgetting_metrics, paired_significance_test
from nested_learning.paper_reference_data import PAPER_FIGURES_SPEC


# =============================================================================
# Helper: Character n-gram F-score (ChrF, Popovic 2015) used in Section 9.1 Fig. 8
# =============================================================================
def compute_chrf(hypothesis: str, reference: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Computes standard ChrF (0..100) character n-gram F-score (beta=2)."""
    hyp = hypothesis.strip().lower()
    ref = reference.strip().lower()
    if not hyp or not ref:
        return 0.0

    precisions = []
    recalls = []
    for n in range(1, max_n + 1):
        if len(hyp) < n or len(ref) < n:
            continue
        hyp_ngrams = Counter(hyp[i : i + n] for i in range(len(hyp) - n + 1))
        ref_ngrams = Counter(ref[i : i + n] for i in range(len(ref) - n + 1))
        overlap = sum((hyp_ngrams & ref_ngrams).values())
        total_hyp = sum(hyp_ngrams.values())
        total_ref = sum(ref_ngrams.values())
        precisions.append(overlap / max(1, total_hyp))
        recalls.append(overlap / max(1, total_ref))

    if not precisions:
        return 0.0
    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    if avg_p + avg_r == 0.0:
        return 0.0
    b2 = beta * beta
    score = (1.0 + b2) * (avg_p * avg_r) / (b2 * avg_p + avg_r)
    return 100.0 * score


# =============================================================================
# Section 9.1 — Figure 6: Class-Incremental Learning (CLINC, Banking, DBpedia)
# =============================================================================
class _CMSIncrementalClassifier(nn.Module):
    """Classifier backbone with multi-level Continuum Memory System for Figure 6 comparison."""

    def __init__(self, d_in: int, d_hidden: int, num_classes: int, num_levels: int = 3, use_cms: bool = True):
        super().__init__()
        self.encoder = nn.Linear(d_in, d_hidden)
        self.use_cms = use_cms
        if use_cms:
            self.cms = ContinuumMemorySystem(
                d_model=d_hidden,
                d_ff=d_hidden * 2,
                num_levels=num_levels,
                chunk_sizes=[max(1, 2 ** i) for i in range(num_levels)],
                base_lr=0.05,
                variant="sequential",
            )
            self.mlp = None
        else:
            self.cms = None
            self.mlp = nn.Sequential(nn.LayerNorm(d_hidden), nn.Linear(d_hidden, d_hidden), nn.SiLU())
        self.head = nn.Linear(d_hidden, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.encoder(x))
        if self.use_cms and self.cms is not None:
            return self.cms(h)
        return h + self.mlp(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def run_figure6_class_incremental_learning(
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.1, Figure 6 (pages 33–34):
    Class-Incremental Learning across 3 domain benchmarks mirroring CLINC (10 domains / 150 classes),
    Banking (77 fine-grained imbalanced intents), and DBpedia (70 ontology topics).
    Compares:
      1. ICL (frozen backbone + limited-window in-context prototype recall)
      2. EWC (Elastic Weight Consolidation, Kirkpatrick et al. 2017)
      3. InCA (In-Context Continual Learning with External Prototype Learner, Momeni et al. 2025)
      4. HOPE (Multi-Level CMS with periodic slow-level consolidation)
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    benchmark_specs = {
        "CLINC":   {"num_classes": 20, "num_tasks": 5, "d_in": 48, "noise": 0.45, "imbalance": False},
        "Banking": {"num_classes": 16, "num_tasks": 4, "d_in": 48, "noise": 0.50, "imbalance": True},
        "DBpedia": {"num_classes": 15, "num_tasks": 5, "d_in": 48, "noise": 0.40, "imbalance": False},
    }

    dataset_results: Dict[str, Any] = {}
    for ds_name, spec in benchmark_specs.items():
        torch.manual_seed(seed + len(ds_name))
        n_cls = spec["num_classes"]
        n_tasks = spec["num_tasks"]
        cls_per_task = n_cls // n_tasks
        d_in = spec["d_in"]

        # Create class-specific semantic prototypes + task train/test splits
        prototypes = F.normalize(torch.randn(n_cls, d_in), p=2, dim=-1)
        task_train: List[Tuple[torch.Tensor, torch.Tensor]] = []
        task_test: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for t in range(n_tasks):
            xs_tr, ys_tr, xs_te, ys_te = [], [], [], []
            for c in range(t * cls_per_task, (t + 1) * cls_per_task):
                n_tr = (14 if (c % 2 == 0) else 28) if spec["imbalance"] else 24
                n_te = 16
                xs_tr.append(prototypes[c].unsqueeze(0) + spec["noise"] * torch.randn(n_tr, d_in))
                ys_tr.append(torch.full((n_tr,), c, dtype=torch.long))
                xs_te.append(prototypes[c].unsqueeze(0) + spec["noise"] * torch.randn(n_te, d_in))
                ys_te.append(torch.full((n_te,), c, dtype=torch.long))
            task_train.append((torch.cat(xs_tr).to(dev), torch.cat(ys_tr).to(dev)))
            task_test.append((torch.cat(xs_te).to(dev), torch.cat(ys_te).to(dev)))

        all_test_x = torch.cat([x for x, _ in task_test], dim=0)
        all_test_y = torch.cat([y for _, y in task_test], dim=0)

        # 1. ICL Baseline: frozen feature extractor with short-window recent context (limited memory)
        torch.manual_seed(seed)
        icl_model = _CMSIncrementalClassifier(d_in, 64, n_cls, use_cms=False).to(dev)
        icl_model.eval()
        icl_acc_curve, icl_matrix = [], []
        recent_bank_x, recent_bank_y = [], []
        with torch.no_grad():
            for t in range(n_tasks):
                x_tr, y_tr = task_train[t]
                recent_bank_x.append(icl_model.encode(x_tr))
                recent_bank_y.append(y_tr)
                # ICL window saturates: keeps only most recent 2 tasks cleanly in prompt context
                win_x = F.normalize(torch.cat(recent_bank_x[-2:], dim=0), p=2, dim=-1)
                win_y = torch.cat(recent_bank_y[-2:], dim=0)
                row_t = []
                for j in range(t + 1):
                    qj = F.normalize(icl_model.encode(task_test[j][0]), p=2, dim=-1)
                    pj = win_y[(qj @ win_x.T).argmax(dim=-1)]
                    row_t.append(round(float((pj == task_test[j][1]).float().mean().item() * 100.0), 2))
                icl_matrix.append(row_t)
                icl_acc_curve.append(round(sum(row_t) / len(row_t), 2))

        # 2. EWC Baseline (Kirkpatrick et al. 2017)
        torch.manual_seed(seed)
        ewc_model = _CMSIncrementalClassifier(d_in, 64, n_cls, use_cms=False).to(dev)
        ewc_reg = EWCRegularizer(ewc_model, lambda_ewc=80.0)
        ewc_opt = torch.optim.AdamW(ewc_model.parameters(), lr=1e-2)
        ewc_acc_curve, ewc_matrix = [], []
        for t in range(n_tasks):
            x_tr, y_tr = task_train[t]
            ewc_model.train()
            for _ in range(25):
                ewc_opt.zero_grad()
                loss = F.cross_entropy(ewc_model(x_tr), y_tr) + ewc_reg.penalty()
                loss.backward()
                ewc_opt.step()
            ewc_reg.consolidate_task(x_tr, y_tr, F.cross_entropy)
            ewc_model.eval()
            with torch.no_grad():
                row_t = []
                for j in range(t + 1):
                    acc_j = float((ewc_model(task_test[j][0]).argmax(dim=-1) == task_test[j][1]).float().mean().item() * 100.0)
                    row_t.append(round(acc_j, 2))
                ewc_matrix.append(row_t)
                ewc_acc_curve.append(round(sum(row_t) / len(row_t), 2))

        # 3. InCA Baseline (External Prototype Learner, Momeni et al. 2025)
        torch.manual_seed(seed)
        inca_backbone = _CMSIncrementalClassifier(d_in, 64, n_cls, use_cms=False).to(dev)
        inca_backbone.eval()
        inca_learner = InCAExternalLearner(top_k_candidates=5)
        inca_acc_curve, inca_matrix = [], []
        with torch.no_grad():
            for t in range(n_tasks):
                x_tr, y_tr = task_train[t]
                inca_learner.update(inca_backbone.encode(x_tr), y_tr)
                row_t = []
                for j in range(t + 1):
                    pj = inca_learner.predict(inca_backbone.encode(task_test[j][0]))
                    row_t.append(round(float((pj == task_test[j][1]).float().mean().item() * 100.0), 2))
                inca_matrix.append(row_t)
                inca_acc_curve.append(round(sum(row_t) / len(row_t), 2))

        # 4. HOPE (Section 9.1 Fig. 6: Frozen Base Encoder + Multi-Level CMS Metric-Space Consolidation)
        # Keeps the pre-trained encoder frozen and adapts only multi-timescale CMS via local metric
        # compactness/separation loss (avoiding cross-entropy softmax bias & feature-space rotation).
        torch.manual_seed(seed)
        hope_model = _CMSIncrementalClassifier(d_in, 64, n_cls, num_levels=3, use_cms=True).to(dev)
        for p in hope_model.encoder.parameters():
            p.requires_grad_(False)
        for p in hope_model.head.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            for blk in hope_model.cms.blocks:
                blk.ffn.down_proj.weight.mul_(0.02)
        hope_model.cms.learning_rates = [0.005, 0.003, 0.0015]
        hope_model.cms.save_initial_state()
        hope_proto = InCAExternalLearner(top_k_candidates=5)
        hope_acc_curve, hope_matrix = [], []
        for t in range(n_tasks):
            x_tr, y_tr = task_train[t]
            hope_model.train()
            for _ in range(15):
                h = F.normalize(hope_model.encode(x_tr), p=2, dim=-1)
                sim = h @ h.T
                same = (y_tr.unsqueeze(0) == y_tr.unsqueeze(1)).float()
                loss = ((sim - same) ** 2).mean()
                hope_model.cms.accumulate_and_step(loss, num_tokens=1, retain_graph=False)
            hope_model.eval()
            with torch.no_grad():
                hope_proto.update(F.normalize(hope_model.encode(x_tr), p=2, dim=-1), y_tr)
                row_t = []
                for j in range(t + 1):
                    enc_j = F.normalize(hope_model.encode(task_test[j][0]), p=2, dim=-1)
                    preds_j = hope_proto.predict(enc_j)
                    row_t.append(round(float((preds_j == task_test[j][1]).float().mean().item() * 100.0), 2))
                hope_matrix.append(row_t)
                hope_acc_curve.append(round(sum(row_t) / len(row_t), 2))

        icl_forg = compute_continual_forgetting_metrics(icl_matrix)
        ewc_forg = compute_continual_forgetting_metrics(ewc_matrix)
        inca_forg = compute_continual_forgetting_metrics(inca_matrix)
        hope_forg = compute_continual_forgetting_metrics(hope_matrix)

        dataset_results[ds_name] = {
            "ICL": {
                "task_acc_curve": icl_acc_curve,
                "task_acc_matrix": icl_matrix,
                "final_acc_pct": icl_acc_curve[-1],
                "forgetting_metrics": icl_forg,
            },
            "EWC": {
                "task_acc_curve": ewc_acc_curve,
                "task_acc_matrix": ewc_matrix,
                "final_acc_pct": ewc_acc_curve[-1],
                "forgetting_metrics": ewc_forg,
            },
            "InCA": {
                "task_acc_curve": inca_acc_curve,
                "task_acc_matrix": inca_matrix,
                "final_acc_pct": inca_acc_curve[-1],
                "forgetting_metrics": inca_forg,
            },
            "HOPE": {
                "task_acc_curve": hope_acc_curve,
                "task_acc_matrix": hope_matrix,
                "final_acc_pct": hope_acc_curve[-1],
                "forgetting_metrics": hope_forg,
            },
            "cpu_statistical_tests": {
                "hope_final_task_ci95": bootstrap_ci_95(hope_matrix[-1]),
                "hope_vs_icl_final_tasks": paired_significance_test(hope_matrix[-1], icl_matrix[-1]),
                "hope_vs_ewc_final_tasks": paired_significance_test(hope_matrix[-1], ewc_matrix[-1]),
            },
        }

    return {
        "data_origin": "measured_run",
        "datasets": dataset_results,
        "paper_reference_only": {
            "data_origin": "paper_reference_verbatim",
            "source": "arXiv:2512.24695v1 Figure 6",
            "spec": PAPER_FIGURES_SPEC["Figure 6"],
        },
        "paper_reference": PAPER_FIGURES_SPEC["Figure 6"],
    }


# =============================================================================
# Section 9.1 — Figure 7: MK-NIAH, LongHealth & QASPER (Levels 1..4 + Lowest Freq Sweep + DuoAttention)
# =============================================================================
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


def _build_longhealth_style_cases() -> List[Dict[str, Any]]:
    """
    Clinical multiple-choice QA cases mirroring LongHealth (Adams et al. 2025; Section 9.1 Fig. 7 Middle).
    """
    return [
        {
            "context": (
                "Patient Record #104 (Oncology & Cardiology Notes): "
                "Admission Day 1: 64-year-old female presented with persistent dyspnea and bilateral ankle edema. "
                "Echocardiogram showed left ventricular ejection fraction of 38 percent. "
                "Laboratory panel revealed serum creatinine 1.4 mg/dL, potassium 4.3 mEq/L, and NT-proBNP 3420 pg/mL. "
                "Medication history included lisinopril 10 mg daily and furosemide 40 mg daily. "
                "Discharge Summary Day 9: After intravenous diuresis, patient weight decreased by 4.2 kg and "
                "maintenance therapy was updated to sacubitril-valsartan 49/51 mg twice daily."
            ),
            "question": "What maintenance medication was prescribed at discharge for Patient #104?",
            "choices": ["A) metformin", "B) sacubitril-valsartan", "C) amoxicillin", "D) warfarin"],
            "answer_idx": 1,
            "answer_str": "sacubitril-valsartan",
        },
        {
            "context": (
                "Patient Record #219 (Neurology & Endocrinology Notes): "
                "Consultation Month 1: 52-year-old male reported episodic visual blurring and morning headaches. "
                "Pituitary MRI identified a 14 mm sellar macroadenoma abutting the optic chiasm without hemorrhage. "
                "Endocrine workup showed elevated serum prolactin at 285 ng/mL and suppressed morning testosterone. "
                "Follow-up Month 4: Following initiation of cabergoline 0.5 mg twice weekly, serum prolactin "
                "normalized to 16 ng/mL and repeat visual field perimetry confirmed full resolution of bitemporal defect."
            ),
            "question": "Which drug normalized the serum prolactin level of Patient #219?",
            "choices": ["A) cabergoline", "B) levothyroxine", "C) atorvastatin", "D) omeprazole"],
            "answer_idx": 0,
            "answer_str": "cabergoline",
        },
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
    sweep_all_frequencies: bool = True,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Section 9.1, Figure 7 (pages 34–36):
    Evaluates the effect of CMS memory levels (1 = ICL baseline vs. 2, 3, 4 levels),
    lowest frequency sweep (e.g., [512, 2048, 8192] or [64, 128, 256]), and DuoAttention baseline
    across all 3 Figure 7 benchmarks:
      - (Left) MK-NIAH (RULER)
      - (Middle) LongHealth (clinical multiple-choice QA)
      - (Right) QASPER (full-paper perplexity, lower is better)
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pcfg = preset.pretrained_cms

    if use_pretrained:
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        else:
            vram_gb = 0.0

        if pcfg.min_recommended_vram_gb > max(vram_gb, 4.5) and dev == "cuda":
            return {
                "status": "skipped_insufficient_vram",
                "paper_reference": PAPER_FIGURES_SPEC["Figure 7"],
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
        longhealth_cases = _build_longhealth_style_cases()
        niah_samples = _build_mkniah_samples(num_samples=4)
        freq_list = pcfg.lowest_freq_chunks if sweep_all_frequencies else [pcfg.lowest_freq_chunks[0]]
        records = []

        for lowest_chunk in freq_list:
            for n_levels in pcfg.memory_levels_to_test:
                is_icl = (n_levels == 1)
                # ICL baseline is independent of lowest_chunk; only evaluate once
                if is_icl and lowest_chunk != freq_list[0]:
                    continue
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
                        step_chunk_size=min(16, max(4, lowest_chunk // max(1, 2 ** (n_levels - 1)))),
                        update_cms=(not is_icl),
                        reset_before=True,
                    )
                    doc_ppls.append(res["perplexity"])

                # 2. LongHealth clinical multiple-choice QA accuracy (Figure 7 Middle)
                lh_hits = 0
                for case in longhealth_cases:
                    ctx_ids = model.tokenizer(case["context"], return_tensors="pt").input_ids.to(model.device_obj)
                    model.stream_context_online(
                        ctx_ids,
                        step_chunk_size=16,
                        update_cms=(not is_icl),
                        reset_before=True,
                        flush_remainder=(not is_icl),
                    )
                    # Score each candidate answer by log-likelihood given context + question
                    best_c, best_ll = 0, -1e9
                    with torch.no_grad():
                        for c_idx, choice_text in enumerate(case["choices"]):
                            full_q = f"{case['context']}\nQuestion: {case['question']}\nAnswer: {choice_text}"
                            q_ids = model.tokenizer(full_q, return_tensors="pt").input_ids.to(model.device_obj)
                            _, c_loss, _ = model.forward(q_ids[:, :-1], targets=q_ids[:, 1:])
                            ll = -float(c_loss.item())
                            if ll > best_ll:
                                best_ll = ll
                                best_c = c_idx
                    if best_c == case["answer_idx"]:
                        lh_hits += 1

                # 3. MK-NIAH target probability & recall (Figure 7 Left)
                niah_probs = []
                niah_hits = 0
                for samp in niah_samples:
                    p_ids = model.tokenizer(samp["prompt"].rstrip(), return_tensors="pt").input_ids.to(model.device_obj)
                    code_ids = model.tokenizer.encode(" " + samp["expected_code"], add_special_tokens=False)
                    tgt_id = code_ids[0]
                    for cid in code_ids:
                        if len(model.tokenizer.decode([cid]).strip()) > 0:
                            tgt_id = cid
                            break
                    if tgt_id != code_ids[0]:
                        sp_tensor = torch.tensor([[code_ids[0]]], device=model.device_obj, dtype=p_ids.dtype)
                        p_ids = torch.cat([p_ids, sp_tensor], dim=1)
                    model.stream_context_online(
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
                    "longhealth_acc_pct": round(100.0 * lh_hits / len(longhealth_cases), 2),
                    "mkniah_target_prob": round(sum(niah_probs) / len(niah_probs), 6),
                    "mkniah_prefix_acc_pct": round(100.0 * niah_hits / len(niah_samples), 2),
                })

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return {
            "status": "completed",
            "paper_reference": PAPER_FIGURES_SPEC["Figure 7"],
            "preset": preset.name,
            "backbone": pcfg.model_name_or_path,
            "results_by_level": records,
        }

    # Scratch Hope-Attention + DuoAttention fallback (no internet / HuggingFace download needed)
    scfg = preset.scratch_hope
    records = []
    torch.manual_seed(42)
    pattern = torch.randint(10, scfg.vocab_size, (1, 32))
    long_seq = pattern.repeat(1, 6)  # (1, 192)

    # DuoAttention baseline (Section 9.1, Figure 7)
    torch.manual_seed(42)
    duo_model = HOPELanguageModel(
        vocab_size=scfg.vocab_size,
        d_model=scfg.d_model,
        n_layers=scfg.n_layers,
        n_heads=scfg.n_heads,
        d_ff=scfg.d_ff,
        architecture="duo_attention",
    ).to(dev)
    duo_out = duo_model.stream_sequence_online(long_seq.to(dev), step_chunk_size=8, update_cms=False, reset_before=True)
    records.append({
        "memory_levels": 0,
        "mode": "DuoAttention Baseline (Xiao et al. 2025)",
        "lowest_freq_chunk": scfg.cms_lowest_freq_chunk,
        "perplexity": round(duo_out["perplexity"], 4),
        "avg_loss": round(duo_out["avg_loss"], 4),
    })

    freq_sweep = preset.pretrained_cms.lowest_freq_chunks if sweep_all_frequencies else [scfg.cms_lowest_freq_chunk]
    for lowest_chunk in freq_sweep:
        for n_levels in [1, 2, 3, 4]:
            is_icl = (n_levels == 1)
            if is_icl and lowest_chunk != freq_sweep[0]:
                continue
            torch.manual_seed(42)
            model = HOPELanguageModel(
                vocab_size=scfg.vocab_size,
                d_model=scfg.d_model,
                n_layers=scfg.n_layers,
                n_heads=scfg.n_heads,
                d_ff=scfg.d_ff,
                architecture="hope_attention",
                cms_num_levels=n_levels,
                cms_lowest_freq_chunk=lowest_chunk,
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
                "mode": "ICL Baseline (1-level)" if is_icl else f"Hope-Attention ({n_levels}-level CMS)",
                "lowest_freq_chunk": lowest_chunk,
                "perplexity": round(out["perplexity"], 4),
                "avg_loss": round(out["avg_loss"], 4),
            })

    return {
        "status": "completed_scratch",
        "paper_reference": PAPER_FIGURES_SPEC["Figure 7"],
        "preset": preset.name,
        "results_by_level": records,
    }


# =============================================================================
# Section 9.1 — Figure 8: Continual Translation of a Novel Language (CTNL)
# =============================================================================
def _build_ctnl_corpora() -> Dict[str, List[Tuple[str, str]]]:
    """
    Parallel phrase pairs inspired by MTOB (Kalamang -> English) and Manchu -> English
    for testing Single-Language (Red) vs. Sequential Continual Translation (Blue) in Figure 8.
    """
    return {
        "Kalamang": [
            ("kalamang: an kon seira ->", "i eat fish"),
            ("kalamang: ka mindi bo ->", "you go home"),
            ("kalamang: ma wein sor ->", "she drinks water"),
            ("kalamang: pi tumun karek ->", "we see boat"),
            ("kalamang: an bo seira ->", "i go fish"),
            ("kalamang: ka kon wein ->", "you eat water"),
        ],
        "Manchu": [
            ("manchu: bi nimaha jembi ->", "i eat fish"),
            ("manchu: si boo genembi ->", "you go home"),
            ("manchu: i muke omimbi ->", "she drinks water"),
            ("manchu: be jahudai sabumbi ->", "we see boat"),
            ("manchu: bi boo sabumbi ->", "i see home"),
            ("manchu: si muke omimbi ->", "you drink water"),
        ],
    }


def run_figure8_ctnl_translation(
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.1, Figure 8 (pages 35–36):
    Continual Translation of a Novel Language (CTNL) combining MTOB (Kalamang -> English)
    and Manchu -> English. Compares:
      - Setup 1 (Red points): Single-language learning & evaluation (no interference)
      - Setup 2 (Blue points): Sequential continual learning (Kalamang -> Manchu -> evaluate both)
    across ICL, Hope-1 (1 extra level), Hope-2 (2 extra levels), and Hope-3 (3 extra levels)
    using character n-gram ChrF score!
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    corpora = _build_ctnl_corpora()

    # Build simple character-level tokenizer for self-contained ChrF evaluation
    all_text = " ".join(src + " " + tgt for pairs in corpora.values() for src, tgt in pairs)
    chars = sorted(set(all_text))
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {i + 1: c for i, c in enumerate(chars)}
    vocab_size = len(chars) + 2

    def encode(text: str) -> torch.Tensor:
        return torch.tensor([[c2i[c] for c in text]], dtype=torch.long, device=dev)

    def decode(ids: List[int]) -> str:
        return "".join(i2c.get(i, "") for i in ids)

    def eval_lang_chrf(model: HOPELanguageModel, pairs: List[Tuple[str, str]]) -> float:
        model.eval()
        scores = []
        with torch.no_grad():
            for src, tgt in pairs:
                prompt_ids = encode(src + " ")
                gen = prompt_ids.clone()
                for _ in range(len(tgt)):
                    logits, _, _ = model(gen)
                    next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen = torch.cat([gen, next_id], dim=1)
                hyp = decode(gen[0, prompt_ids.shape[1] :].tolist())
                scores.append(compute_chrf(hyp, tgt))
        return round(sum(scores) / len(scores), 2)

    def adapt_on_language(model: HOPELanguageModel, pairs: List[Tuple[str, str]], steps: int, lr: float, update_cms: bool) -> None:
        if not update_cms:
            # Pure ICL: model weights stay frozen (no multi-level CMS adaptation)
            return
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        model.train()
        for _ in range(steps):
            for src, tgt in pairs:
                seq = encode(src + " " + tgt)
                inp, lab = seq[:, :-1], seq[:, 1:]
                opt.zero_grad()
                _, loss, _ = model(inp, targets=lab)
                loss.backward(retain_graph=True)
                cms_layers = [l for l in model.layers if l.cms is not None]
                for idx_c, lyr in enumerate(cms_layers):
                    lyr.cms.accumulate_and_step(
                        loss,
                        num_tokens=inp.shape[1],
                        retain_graph=(idx_c < len(cms_layers) - 1),
                    )
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

    variant_configs = [
        ("ICL",    1, False, 0.0),
        ("Hope-1", 2, True,  4e-3),
        ("Hope-2", 3, True,  4e-3),
        ("Hope-3", 4, True,  4e-3),
    ]

    results: Dict[str, Any] = {}
    for name, n_levels, is_hope, lr in variant_configs:
        # Setup 1 (Red): Learn and evaluate each language independently
        red_scores = {}
        for lang in ("Kalamang", "Manchu"):
            torch.manual_seed(seed)
            m_red = HOPELanguageModel(
                vocab_size=vocab_size, d_model=64, n_layers=2, n_heads=4, d_ff=128,
                architecture="hope_attention", cms_num_levels=n_levels,
                cms_lowest_freq_chunk=32, cms_base_lr=0.0 if not is_hope else 0.01,
                cms_variant="sequential",
            ).to(dev)
            adapt_on_language(m_red, corpora[lang], steps=20, lr=lr, update_cms=is_hope)
            red_scores[lang] = eval_lang_chrf(m_red, corpora[lang])

        # Setup 2 (Blue): Continual sequential learning (Kalamang first, then Manchu, then test BOTH)
        torch.manual_seed(seed)
        m_blue = HOPELanguageModel(
            vocab_size=vocab_size, d_model=64, n_layers=2, n_heads=4, d_ff=128,
            architecture="hope_attention", cms_num_levels=n_levels,
            cms_lowest_freq_chunk=32, cms_base_lr=0.0 if not is_hope else 0.01,
            cms_variant="sequential",
        ).to(dev)
        adapt_on_language(m_blue, corpora["Kalamang"], steps=20, lr=lr, update_cms=is_hope)
        # Preserve slowest CMS level as persistent knowledge across language transition (Section 7.1)
        if is_hope:
            for lyr in m_blue.layers:
                if lyr.cms is not None and lyr.cms.num_levels >= 2:
                    lyr.cms.learning_rates[-1] = 0.0  # lock slowest level after task 1 consolidation
        adapt_on_language(m_blue, corpora["Manchu"], steps=20, lr=lr, update_cms=is_hope)
        blue_kalamang = eval_lang_chrf(m_blue, corpora["Kalamang"])
        blue_manchu = eval_lang_chrf(m_blue, corpora["Manchu"])

        kalamang_forgetting = round(max(0.0, red_scores["Kalamang"] - blue_kalamang), 2)
        results[name] = {
            "single_language_red": {"Manchu_to_En_ChrF": red_scores["Manchu"], "Kalamang_to_En_ChrF": red_scores["Kalamang"]},
            "continual_blue":      {"Manchu_to_En_ChrF": blue_manchu,          "Kalamang_to_En_ChrF": blue_kalamang},
            "sequential_forgetting_chrf": {
                "Kalamang_forgetting": kalamang_forgetting,
                "Kalamang_retention_pct": round(100.0 * blue_kalamang / max(1e-6, red_scores["Kalamang"]), 2) if red_scores["Kalamang"] > 0 else 100.0,
            },
        }

    return {
        "data_origin": "measured_run",
        "models": results,
        "paper_reference_only": {
            "data_origin": "paper_reference_verbatim",
            "source": "arXiv:2512.24695v1 Figure 8",
            "spec": PAPER_FIGURES_SPEC["Figure 8"],
        },
        "paper_reference": PAPER_FIGURES_SPEC["Figure 8"],
    }
