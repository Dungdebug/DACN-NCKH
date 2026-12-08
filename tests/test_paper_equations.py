"""
Comprehensive Mathematical & Architectural Verification Suite for Nested Learning (arXiv:2512.24695v1).
Tests every core equation and architectural invariant reported in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

from nested_learning.optimizers import (
    DeltaGD,
    dgd_step_matrix,
    DeltaMomentumOptimizer,
    FeatureMapMomentumOptimizer,
    DeepMomentumGD,
    M3Optimizer,
    MuonOptimizer,
    AdaMuonOptimizer,
    newton_schulz_orthogonalize,
)
from nested_learning.cms import ContinuumMemorySystem, SwiGLUFFN
from nested_learning.titans import DeepSelfReferentialTitans, CausalLocalConv1d
from nested_learning.hope import (
    HOPELanguageModel,
    EWCRegularizer,
    InCAExternalLearner,
)
from nested_learning.hope.pretrained import _LayerFFNToCMSWrapper
from nested_learning.configs import get_preset
from nested_learning.paper_reference_data import (
    get_complete_paper_reference,
    render_paper_tables_markdown,
)
from nested_learning.experiments import (
    run_figure4_toy_curvature,
    compute_chrf,
)


def test_eq56_eq57_dgd_sherman_morrison_exactness():
    """
    Verifies Section 4.5 Equations (56)–(57) & Appendix C Equations (113)–(121):
    `dgd_step_matrix` must match the exact closed-form minimizer of:
        argmin_W  1/2 ||W x_t - u_t||_2^2 + 1/(2 eta) ||W - W_t||_F^2
    where u_t = -grad_y L(W_t; x_t) and grad_W L = grad_y L @ x_t^T.
    """
    torch.manual_seed(0)
    d_out, d_in = 12, 8
    W_t = torch.randn(d_out, d_in, dtype=torch.float64)
    x_t = F.normalize(torch.randn(d_in, dtype=torch.float64), p=2, dim=0)  # ||x_t||_2 = 1
    grad_y = torch.randn(d_out, dtype=torch.float64)
    u_t = -grad_y
    grad_W = torch.outer(grad_y, x_t)
    eta = 0.35

    # Exact closed-form solution via matrix inverse: (W_t + eta u_t x_t^T) (I + eta x_t x_t^T)^{-1}
    eye = torch.eye(d_in, dtype=torch.float64)
    W_exact = (W_t + eta * torch.outer(u_t, x_t)) @ torch.linalg.inv(eye + eta * torch.outer(x_t, x_t))

    # DGD Sherman-Morrison formula (Equation 57)
    W_dgd = dgd_step_matrix(
        weight=W_t,
        grad_weight=grad_W,
        layer_input=x_t.unsqueeze(0),
        lr=eta,
        retention=1.0,
        normalize_input=False,
    )
    assert torch.allclose(W_exact, W_dgd, atol=1e-10)


def test_delta_gd_optimizer_hooks_decrease_loss():
    """Verifies DeltaGD PyTorch Optimizer with forward pre-hooks decreases regression loss."""
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 4))
    opt = DeltaGD(model.parameters(), lr=0.25, retention=1.0, normalize_input=True, input_decay_scale=0.01)
    opt.register_model(model)

    x = torch.randn(64, 16)
    w_true = torch.randn(16, 4) * 0.5
    y = torch.tanh(x @ w_true)
    init_loss = F.mse_loss(model(x), y).item()
    for _ in range(50):
        opt.zero_grad()
        loss = F.mse_loss(model(x), y)
        loss.backward()
        opt.step()
    final_loss = F.mse_loss(model(x), y).item()
    opt.remove_hooks()
    assert final_loss < init_loss * 0.5


def test_figure4_delta_momentum_and_dmgd():
    """Verifies Equations (48)–(53): Delta Momentum converges faster on Figure 4 psi(r, theta), and DMGD works."""
    res = run_figure4_toy_curvature(steps=250)
    assert res["delta_momentum"]["final_loss"] <= res["standard_momentum"]["final_loss"]
    assert res["delta_momentum"]["steps_to_1e-3"] <= res["standard_momentum"]["steps_to_1e-3"]

    torch.manual_seed(2)
    lin = nn.Linear(10, 2)
    opt = DeepMomentumGD(lin.parameters(), lr=1e-2, inner_lr=5e-2, chunk_dim=10, output_nonlinearity="tanh")
    x = torch.randn(32, 10)
    y = torch.randn(32, 2)
    l0 = F.mse_loss(lin(x), y).item()
    for _ in range(20):
        opt.zero_grad()
        F.mse_loss(lin(x), y).backward()
        opt.step()
    assert F.mse_loss(lin(x), y).item() < l0


def test_m3_optimizer_and_newton_schulz_orthogonality():
    """
    Verifies Section 4.2 Eq. (44) & Section 7.2 Algorithm 1 (M3 Optimizer):
    - Both quintic and cubic_eq44 Newton-Schulz map random matrices close to semi-orthogonal (O O^T ~ I).
    - M3 updates slow memory M^(2) strictly at multiples of `frequency`.
    """
    torch.manual_seed(3)
    G = torch.randn(8, 16)
    O_quin = newton_schulz_orthogonalize(G, steps=6, variant="quintic")
    O_cubic = newton_schulz_orthogonalize(G, steps=12, variant="cubic_eq44", zeta=0.2)
    eye = torch.eye(8)
    # Semi-orthogonal rows have singular values clustered near 1
    assert torch.norm(O_quin @ O_quin.T - eye) < 1.5
    assert torch.norm(O_cubic @ O_cubic.T - eye) < 1.5

    model = nn.Linear(12, 6, bias=False)
    opt = M3Optimizer(model.parameters(), lr=5e-3, frequency=4, alpha=0.5)
    x = torch.randn(16, 12)
    y = torch.randn(16, 6)

    for step_idx in range(1, 5):
        opt.zero_grad()
        F.mse_loss(model(x), y).backward()
        opt.step()
        st = opt.state[model.weight]
        if step_idx < 4:
            # Before step 4, slow momentum M^(2) has not fired yet!
            assert torch.all(st["m2"] == 0.0)
        else:
            # At step 4 (t % frequency == 0), slow momentum M^(2) updates!
            assert torch.norm(st["m2"]) > 0.0


def test_eq71_exact_multi_step_gradient_accumulation():
    """
    CRITICAL TEST — Equation (71) (page 27):
    Verifies that feeding 4 consecutive mini-chunks of 4 tokens (total 16 tokens) into a CMS
    with chunk_sizes=[4, 16]:
    1. Leaves Level 1 (C=16) weights STRICTLY UNCHANGED after steps 1, 2, 3 (tokens 4, 8, 12).
    2. At step 4 (token 16), updates Level 1 using the EXACT accumulated gradient across ALL 4 mini-chunks
       (not merely the 4th mini-chunk!).
    """
    torch.manual_seed(4)
    cms_stream = ContinuumMemorySystem(
        d_model=16,
        d_ff=32,
        num_levels=2,
        chunk_sizes=[4, 16],
        learning_rates=[0.0, 0.1],  # Freeze Level 0 so intermediate state is identical across chunks!
        variant="sequential",
        grad_reduction="mean",
    )
    cms_batch = ContinuumMemorySystem(
        d_model=16,
        d_ff=32,
        num_levels=2,
        chunk_sizes=[4, 16],
        learning_rates=[0.0, 0.1],
        variant="sequential",
        grad_reduction="mean",
    )
    cms_batch.load_state_dict(cms_stream.state_dict())
    cms_batch.save_initial_state()

    x_full = torch.randn(1, 16, 16)
    target_full = torch.randn(1, 16, 16)

    init_lvl1_w = cms_stream.blocks[1].ffn.gate_proj.weight.detach().clone()

    # Stream in 4 chunks of 4 tokens
    for i in range(4):
        x_sub = x_full[:, i * 4 : (i + 1) * 4, :]
        t_sub = target_full[:, i * 4 : (i + 1) * 4, :]
        y_sub = cms_stream(x_sub)
        loss_sub = 0.5 * ((y_sub - t_sub) ** 2).mean()
        updated = cms_stream.accumulate_and_step(loss_sub, num_tokens=4)
        if i < 3:
            assert 1 not in updated
            assert torch.equal(cms_stream.blocks[1].ffn.gate_proj.weight, init_lvl1_w)
        else:
            assert 1 in updated

    # Compare against single 16-token full-window gradient update!
    y_all = cms_batch(x_full)
    loss_all = 0.5 * ((y_all - target_full) ** 2).mean()
    cms_batch.accumulate_and_step(loss_all, num_tokens=16)

    for p_stream, p_batch in zip(cms_stream.blocks[1].parameters(), cms_batch.blocks[1].parameters()):
        assert torch.allclose(p_stream, p_batch, atol=1e-6)


def test_eq72_nested_cms_and_section7_3_pretrained_identity():
    """
    Verifies:
    1. Equation (72) Nested CMS resets faster child level to theta_0 when slower level updates.
    2. Section 7.3 Ad-hoc Level Stacking produces 100% bit-identical outputs to original SwiGLU MLP
       across 1, 2, 3, and 4 levels when eta == 0 (zero representation jump!).
    """
    torch.manual_seed(5)
    cms_nested = ContinuumMemorySystem(
        d_model=16,
        d_ff=32,
        num_levels=2,
        chunk_sizes=[4, 8],
        learning_rates=[0.05, 0.05],
        variant="nested",
    )
    init_fast_w = cms_nested.blocks[0].ffn.up_proj.weight.detach().clone()

    # Step 1 (4 tokens): fast level 0 updates, slow level 1 does not
    out1 = cms_nested(torch.randn(1, 4, 16))
    cms_nested.accumulate_and_step(out1.pow(2).mean(), num_tokens=4)
    assert not torch.equal(cms_nested.blocks[0].ffn.up_proj.weight, init_fast_w)

    # Step 2 (4 more tokens -> 8 total): slow level 1 updates AND re-initializes fast level 0 to theta_0!
    out2 = cms_nested(torch.randn(1, 4, 16))
    cms_nested.accumulate_and_step(out2.pow(2).mean(), num_tokens=4)
    assert torch.allclose(cms_nested.blocks[0].ffn.up_proj.weight, init_fast_w, atol=1e-7)

    # Section 7.3 Pre-trained SwiGLU identity test across k=1,2,3,4
    orig_mlp = SwiGLUFFN(d_model=32, d_ff=64, bias=False)
    norm_layer = nn.RMSNorm(32) if hasattr(nn, "RMSNorm") else nn.LayerNorm(32)
    x_test = torch.randn(2, 10, 32)
    expected = orig_mlp(norm_layer(x_test))

    for k in (1, 2, 3, 4):
        wrapper = _LayerFFNToCMSWrapper(
            orig_mlp=orig_mlp,
            post_attn_norm=norm_layer,
            d_model=32,
            d_ff=64,
            num_levels=k,
            chunk_sizes=None,
            lowest_freq_chunk=64,
            learning_rates=None,
            base_lr=0.0,
            variant="independent",
            inner_optimizer="sgd",
        )
        actual = wrapper(norm_layer(x_test))
        assert torch.allclose(expected, actual, atol=1e-6), f"Mismatch for k={k} levels!"


def test_self_referential_titans_causality_and_meta_gradients():
    """
    Verifies Section 8.1–8.3:
    1. CausalLocalConv1d(k=4) + DeepSelfReferentialTitans is strictly causal within and across chunks.
    2. Outer-loop gradients flow cleanly into ALL 6 meta-learned initial states M_{square, 0}
       (square in {k, v, q, eta, alpha, memory}).
    3. Linear recurrent variants Eq. (92) and Eq. (93) execute cleanly.
    """
    torch.manual_seed(6)
    titans = DeepSelfReferentialTitans(
        d_model=32,
        d_mem=16,
        mem_chunk_size=1,  # Token-by-token online mode (Eq. 86–88)
        proj_chunk_size=1,
        conv_kernel_size=4,
    )

    x1 = torch.randn(2, 12, 32)
    x2 = x1.clone()
    x2[:, 7:, :] += 5.0  # Perturb future tokens t >= 7

    y1, _ = titans(x1)
    y2, _ = titans(x2)
    # Strict causality: tokens 0..6 must be completely unaffected by perturbations at t >= 7!
    assert torch.allclose(y1[:, :7, :], y2[:, :7, :], atol=1e-6)

    # Outer-loop backpropagation to meta-learned initial states M_{square, 0}
    titans_chunk = DeepSelfReferentialTitans(d_model=32, d_mem=16, mem_chunk_size=4, proj_chunk_size=4)
    out, _ = titans_chunk(torch.randn(2, 12, 32))
    loss = out.pow(2).mean()
    loss.backward()

    for sq_name, mem_mod in titans_chunk.memories.items():
        assert mem_mod.w1_init.grad is not None, f"Missing outer grad on {sq_name}.w1_init"
        assert mem_mod.w2_init.grad is not None, f"Missing outer grad on {sq_name}.w2_init"

    # Linear matrix-valued variants (Eq. 92 & Eq. 93)
    for arch in ("linear_l2", "linear_dot"):
        t_lin = DeepSelfReferentialTitans(d_model=16, memory_arch=arch, mem_chunk_size=4, proj_chunk_size=4)
        y_lin, _ = t_lin(torch.randn(2, 8, 16))
        assert y_lin.shape == (2, 8, 16)


def test_hope_hope_attention_and_dual_presets():
    """
    Verifies full HOPE, Hope-Attention, streaming CMS updates, and meta-device instantiation
    of both `small_gpu` and `paper_exact` (760M+ scale) presets.
    """
    torch.manual_seed(7)
    for arch in ("hope", "hope_attention", "transformer"):
        model = HOPELanguageModel(
            vocab_size=64,
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            architecture=arch,
            cms_num_levels=3,
            cms_lowest_freq_chunk=16,
            mem_chunk_size=4,
            proj_chunk_size=4,
        )
        ids = torch.randint(0, 64, (1, 24))
        stats = model.stream_sequence_online(ids, step_chunk_size=4, update_cms=True)
        assert stats["tokens_processed"] == 23
        assert stats["perplexity"] > 1.0

    # Verify both presets instantiate cleanly (paper_exact on meta device)
    p_small = get_preset("small_gpu")
    p_exact = get_preset("paper_exact")
    assert p_exact.pretrained_cms.lowest_freq_chunks == [512, 2048, 8192]
    assert p_small.pretrained_cms.model_name_or_path == "HuggingFaceTB/SmolLM2-135M"

    with torch.device("meta"):
        sc = p_exact.scratch_hope
        m_exact = HOPELanguageModel(
            vocab_size=sc.vocab_size,
            d_model=sc.d_model,
            n_layers=sc.n_layers,
            n_heads=sc.n_heads,
            d_ff=sc.d_ff,
            d_mem=sc.d_mem,
            architecture="hope",
            cms_num_levels=sc.cms_num_levels,
            cms_lowest_freq_chunk=sc.cms_lowest_freq_chunk,
        )
        assert m_exact.count_parameters()["total"] > 700_000_000


def test_eq42_eq51_eq52_muon_adamuon_feature_map_and_ns_dmgd():
    """Verifies Muon (Eq. 42), AdaMuon (Fig. 12), FeatureMapMomentum (Eq. 51), and DMGD+NewtonSchulz (Eq. 52)."""
    torch.manual_seed(11)
    x = torch.randn(32, 12)
    y = torch.randn(32, 4)

    for opt_cls, kwargs in [
        (MuonOptimizer, dict(lr=5e-3, momentum=0.9)),
        (AdaMuonOptimizer, dict(lr=5e-3, betas=(0.1, 0.02))),
        (FeatureMapMomentumOptimizer, dict(lr=2e-3, alpha=0.9, feature_map="poly3", preconditioner="rms")),
        (DeltaMomentumOptimizer, dict(lr=2e-3, alpha=0.9, preconditioner="rms")),
        (DeepMomentumGD, dict(lr=5e-3, inner_lr=2e-2, chunk_dim=12, output_nonlinearity="newton_schulz")),
    ]:
        lin = nn.Linear(12, 4, bias=False)
        opt = opt_cls(lin.parameters(), **kwargs)
        l0 = F.mse_loss(lin(x), y).item()
        for _ in range(15):
            opt.zero_grad()
            F.mse_loss(lin(x), y).backward()
            opt.step()
        l1 = F.mse_loss(lin(x), y).item()
        assert l1 < l0, f"{opt_cls.__name__} failed: l0={l0:.4f} -> l1={l1:.4f}"


def test_titans_dual_chunk_buffering_and_all_baseline_architectures():
    """
    Verifies:
    1. Section 8.2 dual chunking (`mem_chunk_size=4, proj_chunk_size=12`) runs cleanly and propagates gradients.
    2. All paper baseline architectures ('transformer', 'duo_attention', 'linear', 'deltanet', 'titans', 'lstm') work.
    3. EWCRegularizer, InCAExternalLearner, and ChrF helper behave accurately.
    """
    torch.manual_seed(12)
    t_dual = DeepSelfReferentialTitans(d_model=24, d_mem=12, mem_chunk_size=4, proj_chunk_size=12)
    out, _ = t_dual(torch.randn(2, 12, 24))
    out.pow(2).mean().backward()
    assert t_dual.memories["k"].w1_init.grad is not None
    assert t_dual.memories["memory"].w1_init.grad is not None

    ids = torch.randint(0, 32, (2, 16))
    for arch in ("transformer", "duo_attention", "linear", "deltanet", "titans", "lstm", "hope_attention", "hope"):
        m = HOPELanguageModel(vocab_size=32, d_model=24, n_layers=1, n_heads=4, d_ff=48, architecture=arch)
        logits, loss, _ = m(ids[:, :-1], targets=ids[:, 1:])
        assert logits.shape == (2, 15, 32)
        assert loss is not None and torch.isfinite(loss)

    # EWC & InCA & ChrF checks
    clf = nn.Linear(8, 3)
    ewc = EWCRegularizer(clf, lambda_ewc=10.0)
    ewc.consolidate_task(torch.randn(10, 8), torch.randint(0, 3, (10,)), F.cross_entropy)
    assert ewc.penalty().item() == 0.0
    with torch.no_grad():
        clf.weight.add_(0.1)
    assert ewc.penalty().item() > 0.0

    inca = InCAExternalLearner()
    embs = torch.eye(4)
    inca.update(embs, torch.tensor([0, 1, 2, 3]))
    assert torch.equal(inca.predict(embs), torch.tensor([0, 1, 2, 3]))
    assert compute_chrf("i eat fish", "i eat fish") == pytest.approx(100.0, abs=1e-4)


def test_paper_reference_tables_completeness():
    """Verifies all 6 verbatim tables & 8 figure specs from arXiv:2512.24695v1 are complete."""
    ref = get_complete_paper_reference()
    assert len(ref["table_1_niah"]["single_needle"]) == 3
    assert len(ref["table_1_niah"]["multi_needle"]) == 3
    assert len(ref["table_2_lm_reasoning"]["760M_30B"]) == 11
    assert len(ref["table_2_lm_reasoning"]["1.3B_100B"]) == 11
    assert ref["table_2_lm_reasoning"]["1.3B_100B"][-1]["avg"] == 58.04
    assert len(ref["table_3_short_icr"]) == 5
    assert len(ref["table_4_mad"]) == 5
    assert len(ref["table_5_formal_languages"]) == 6
    assert len(ref["table_6_ablations"]) == 8
    assert len(ref["figures_spec"]) == 8
    md = render_paper_tables_markdown()
    assert "Table 1" in md and "Table 6" in md and "58.04" in md


def test_training_tracker_persistence_and_ai_handoff_report(tmp_path):
    """Verifies atomic training_state.json persistence, resume detection, and AI_HANDOFF_REPORT.md generation."""
    from nested_learning.training_tracker import TrainingProgressTracker

    tracker = TrainingProgressTracker(preset="small_gpu", workspace_root=str(tmp_path), fresh=True)
    tracker.set_environment({"device_name": "TestGPU", "vram_gb": 4.0, "cuda_available": False}, "2.x", "none")
    tracker.start_stage("real_pretrain_table2")
    tracker.complete_stage("real_pretrain_table2", elapsed_seconds=1.25, summary="PPL 10.0 -> 3.2", metrics={"val_ppl": 3.2})
    assert tracker.is_stage_completed("real_pretrain_table2")
    assert not tracker.is_stage_completed("optimizers_cpu_gpu")

    # Reload from disk in a fresh instance (simulating next-day / next-AI session)
    reloaded = TrainingProgressTracker(preset="small_gpu", workspace_root=str(tmp_path))
    assert reloaded.is_stage_completed("real_pretrain_table2")
    assert "optimizers_cpu_gpu" in reloaded.get_pending_stage_ids()
    handoff_file = tmp_path / "AI_HANDOFF_REPORT.md"
    assert handoff_file.exists()
    content = handoff_file.read_text(encoding="utf-8")
    assert "PPL 10.0 -> 3.2" in content and "--resume" in content


def test_real_7_datasets_registry_and_packing():
    """Verifies all 7 official HuggingFace dataset definitions and token packing helper."""
    from nested_learning.datasets_loader import REAL_DATASETS_REGISTRY
    from nested_learning.experiments.exp_real_datasets import _texts_to_token_chunks

    expected = {"fineweb_edu", "tinystories", "wikitext", "qasper", "babilong", "squad", "dbpedia_14"}
    assert set(REAL_DATASETS_REGISTRY.keys()) == expected

    class _DummyTok:
        eos_token_id = 0
        def encode(self, txt, add_special_tokens=False):
            return [ord(c) % 60 + 1 for c in txt]

    seqs = _texts_to_token_chunks(["hello world nested learning"] * 4, _DummyTok(), seq_len=16)
    assert seqs.ndim == 2 and seqs.shape[1] == 16 and seqs.shape[0] >= 4


def test_compute_scheduler_cpu_gpu_split_and_telemetry():
    """Verifies ComputeScheduler CPU thread pool, tensor pinning, and real hardware profiling."""
    from nested_learning.compute_scheduler import ComputeScheduler

    sched = ComputeScheduler(max_cpu_workers=2)
    fut = sched.submit_cpu(lambda a, b: a + b, 17, 25)
    assert fut.result() == 42

    with sched.profile_stage("CPU+GPU") as tel:
        t = sched.pin_for_gpu(torch.ones(4, 8))
        g = sched.to_gpu(t)
        assert g.shape == (4, 8)
    assert tel["wall_seconds"] >= 0.0 and tel["ram_rss_mb"] > 0.0
    sched.shutdown()


def test_hardware_scanner_and_cross_machine_training_plan():
    """Verifies real CPU/GPU probing, 6 adaptive hardware tiers, OOM guard, and cross-machine resume."""
    from nested_learning.hardware_planner import (
        scan_machine_hardware,
        build_adaptive_training_plan,
        format_hardware_plan_report,
    )

    # 1. Real hardware probe on current machine
    real_hw = scan_machine_hardware()
    assert real_hw["cpu"]["physical_cores"] >= 1
    assert real_hw["memory"]["ram_total_gb"] > 0.0
    assert real_hw["accelerator"]["type"] in ("cuda", "mps", "cpu")
    live_plan = build_adaptive_training_plan(hw=real_hw)
    rendered = format_hardware_plan_report(live_plan)
    assert "QUÉT PHẦN CỨNG MÁY HIỆN TẠI" in rendered and live_plan["selected_preset"] in ("small_gpu", "paper_exact")

    def _profile(acc_type: str, vram: float, free_vram: float, gpu_name: str = "GPU", gpu_count: int = 1, bf16: bool = True, tf32: bool = True, phys: int = 8, ram: float = 16.0):
        return {
            "hostname": "test-node",
            "os": "Linux 6.x",
            "python_version": "3.12",
            "torch_version": "2.x",
            "cuda_version": "12.6" if acc_type == "cuda" else "none",
            "cpu": {"brand": "Test CPU", "physical_cores": phys, "logical_threads": phys * 2, "freq": None},
            "memory": {"ram_total_gb": ram, "ram_available_gb": ram * 0.7, "disk_free_gb": 100.0},
            "accelerator": {
                "type": acc_type,
                "cuda_available": acc_type == "cuda",
                "mps_available": acc_type == "mps",
                "gpu_count": gpu_count if acc_type == "cuda" else 0,
                "primary_gpu_name": gpu_name,
                "primary_vram_gb": vram,
                "primary_free_vram_gb": free_vram,
                "total_cluster_vram_gb": vram * gpu_count,
                "bf16_supported": bf16,
                "tf32_supported": tf32,
                "fp16_tensor_cores": acc_type == "cuda",
                "gpus": (
                    [{"index": 0, "name": gpu_name, "total_vram_gb": vram, "free_vram_gb": free_vram, "compute_capability": "8.6", "multi_processor_count": 32, "tf32_supported": tf32, "fp16_tensor_cores": True}]
                    if acc_type == "cuda"
                    else []
                ),
            },
        }

    # 2. Tier 0: CPU-only machine
    p_cpu = build_adaptive_training_plan(hw=_profile("cpu", 0.0, 0.0, "None", 0, False, False, phys=6), existing_checkpoints={})
    assert p_cpu["tier_id"] == "cpu_only"
    assert p_cpu["selected_preset"] == "small_gpu"
    assert p_cpu["training_params"]["pin_memory"] is False
    assert p_cpu["training_params"]["batch_size"] == 4

    # 3. Tier 3: Mid-range GPU (RTX 3060 12GB)
    p_mid = build_adaptive_training_plan(hw=_profile("cuda", 12.0, 11.2, "RTX 3060"), existing_checkpoints={})
    assert p_mid["tier_id"] == "gpu_mid_vram"
    assert p_mid["training_params"]["batch_size"] == 16
    assert p_mid["training_params"]["seq_len"] == 128

    # 4. Tier 4: High-end GPU (RTX 4090 24GB) fresh vs cross-machine --resume from small_gpu checkpoint
    hw_4090 = _profile("cuda", 24.0, 23.0, "RTX 4090")
    p_4090_fresh = build_adaptive_training_plan(hw=hw_4090, existing_checkpoints={}, resume=False)
    assert p_4090_fresh["selected_preset"] == "paper_exact"

    fake_ckpt = {"small_gpu": {"path": "checkpoints/small_gpu/hope_lm_real_latest.pt", "size_mb": 165.6, "step": 160, "best_holdout_ppl": 385.74, "config": {}}}
    p_4090_resume = build_adaptive_training_plan(hw=hw_4090, existing_checkpoints=fake_ckpt, resume=True)
    assert p_4090_resume["selected_preset"] == "small_gpu"
    assert p_4090_resume["training_params"]["batch_size"] == 24
    assert p_4090_resume["training_params"]["train_steps"] >= 500
    assert p_4090_resume["resume_note"] is not None

    # 5. Tier 5: Datacenter Multi-GPU (2x H100 80GB)
    p_dc = build_adaptive_training_plan(hw=_profile("cuda", 80.0, 79.0, "NVIDIA H100", gpu_count=2, phys=64, ram=256.0), existing_checkpoints={})
    assert p_dc["tier_id"] == "gpu_datacenter"
    assert p_dc["selected_preset"] == "paper_exact"
    assert p_dc["training_params"]["train_steps"] == 1000

    # 6. Dynamic OOM Guard when GPU has low currently free VRAM
    p_low_free = build_adaptive_training_plan(hw=_profile("cuda", 8.0, 1.8, "RTX 4060"), existing_checkpoints={})
    assert p_low_free["training_params"]["batch_size"] <= 8
    assert p_low_free["training_params"]["seq_len"] <= 64
    assert len(p_low_free["warnings"]) >= 1


def test_structure_aligned_cms_and_elastic_anchor_titans():
    """
    Verifies core `baseline-cai-tien` research contributions:
      1. DocumentStructureParser hierarchical parsing & query-grounded evidence retrieval
      2. StructureAlignedCMS boundary-triggered RMS-normalized update + elastic anchor
      3. Elastic-Anchor Bounded Titans long-context (ctx=256) finite & norm-bounded outputs
      4. SQuAD EM & Token F1 helper accuracy
    """
    from nested_learning.cms.structure_aligned_cms import (
        DocumentStructureParser,
        StructureAlignedCMS,
        compute_qa_em_f1,
    )

    doc = (
        "## Section 1: Introduction\n"
        "Nested Learning models memory as multi-timescale associative optimization.\n\n"
        "## Section 2: Experiments\n"
        "Mary went to the kitchen. Later John moved to the garden. Finally Mary travelled to the office."
    )
    units = DocumentStructureParser.parse_document(doc)
    assert len(units) >= 4
    assert any(u.is_paragraph_end for u in units) and any(u.is_section_end for u in units)

    grounded, scored = DocumentStructureParser.select_grounded_evidence(doc, "Where is Mary?", top_k_units=2)
    assert "office" in grounded.lower() and max(u.relevance_score for u in scored) > 0.0

    # SA-CMS boundary-triggered RMS-normalized update with elastic anchor
    torch.manual_seed(7)
    sa_cms = StructureAlignedCMS(d_model=24, d_ff=48, num_levels=3, chunk_sizes=[16, 64, 256], base_lr=0.01, anchor_lambda=0.05)
    x = torch.randn(1, 6, 24)
    loss = sa_cms(x).pow(2).mean()
    # Even though num_tokens=6 < chunk_sizes[0]=16, sentence boundary trigger flushes level 0 immediately!
    updated = sa_cms.accumulate_and_step_structured(
        loss, num_tokens=6, structural_triggers={0: True, 1: False, 2: False}, importance_weight=1.5
    )
    assert updated == [0] and sa_cms.update_counts[0] == 1 and sa_cms.update_counts[1] == 0

    # Elastic-Anchor Bounded Titans long-context stability (ctx=256)
    torch.manual_seed(9)
    hope_imp = HOPELanguageModel(
        vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, d_mem=16,
        architecture="hope", dropout=0.1, elastic_anchor=True, structure_aligned_cms=True,
    )
    hope_imp.eval()
    long_ids = torch.randint(0, 64, (2, 256))
    with torch.no_grad():
        logits, _, _ = hope_imp(long_ids)
    assert logits.shape == (2, 256, 64) and torch.isfinite(logits).all()
    assert logits.abs().max().item() < 50.0

    # SQuAD EM / Token F1 checks
    em1, f1_1 = compute_qa_em_f1("the office", "office")
    assert em1 == 100.0 and f1_1 == 100.0
    em2, f1_2 = compute_qa_em_f1("blue sky", "blue ocean")
    assert em2 == 0.0 and f1_2 == pytest.approx(50.0, abs=0.1)


def test_real_evaluation_metrics_auroc_f1_mae_rmse():
    """Verifies exact Loss, Accuracy, Macro Precision/Recall/F1, Macro OvR AUROC, MAE, RMSE, and Class Balance."""
    from nested_learning.metrics import (
        compute_multiclass_metrics,
        compute_class_balance_report,
        compute_qa_em_precision_recall_f1,
    )

    # Perfect separation across 4 classes
    scores = torch.eye(4).repeat(3, 1) * 2.0
    targets = torch.tensor([0, 1, 2, 3] * 3)
    m = compute_multiclass_metrics(scores, targets, num_classes=4, temperature=0.1)
    assert m["accuracy_pct"] == 100.0
    assert m["macro_precision_pct"] == 100.0
    assert m["macro_recall_pct"] == 100.0
    assert m["macro_f1_pct"] == 100.0
    assert m["macro_auroc"] == 1.0
    assert m["prob_mae"] < 0.01 and m["prob_rmse"] < 0.01

    bal = compute_class_balance_report(targets.tolist(), num_classes=4)
    assert bal["is_balanced"] and bal["imbalance_ratio"] == 1.0 and bal["valid_label_pct"] == 100.0

    em, prec, rec, f1 = compute_qa_em_precision_recall_f1("blue sky today", "blue ocean")
    assert em == 0.0 and prec == pytest.approx(33.33, abs=0.1) and rec == pytest.approx(50.0, abs=0.1) and f1 == pytest.approx(40.0, abs=0.1)
