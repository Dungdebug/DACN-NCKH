from __future__ import annotations

from pathlib import Path
import json

from nested_learning.compute_scheduler import ComputeScheduler
from nested_learning.hardware_planner import (
    build_adaptive_training_plan,
    format_hardware_plan_report,
    save_hardware_plan,
    scan_machine_hardware,
)
from nested_learning.metrics import (
    bootstrap_ci_95,
    compute_continual_forgetting_metrics,
    paired_significance_test,
)
from nested_learning.experiments.exp_long_context import run_figure10_context_usage_perplexity
from nested_learning.experiments.exp_cms_and_niah import run_figure6_class_incremental_learning


def test_hardware_planner_generates_complete_adaptive_plan(tmp_path: Path):
    hw = scan_machine_hardware()
    plan = build_adaptive_training_plan(hw=hw, resume=True)
    tp = plan["training_params"]

    for key in (
        "batch_size",
        "grad_accum_steps",
        "seq_len",
        "effective_batch_tokens",
        "train_steps",
        "max_steps",
        "target_tokens",
        "precision",
        "safe_vram_cap_mb",
        "vram_memory_fraction",
        "cpu_workers",
        "torch_num_threads",
        "struct_hope_params",
    ):
        assert key in tp

    out = save_hardware_plan(plan, str(tmp_path / "hardware_plan.json"))
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["selected_preset"] in ("small_gpu", "paper_exact")
    report_txt = format_hardware_plan_report(plan)
    assert "grad_accum=" in report_txt
    assert "Trần VRAM an toàn" in report_txt


def test_compute_scheduler_cpu_stats_and_forgetting_metrics():
    plan = build_adaptive_training_plan()
    sched = ComputeScheduler(hardware_plan=plan)
    try:
        summary = sched.summary_dict()
        assert "safe_vram_cap_mb" in summary
        assert any("bootstrap" in t.lower() for t in summary["workload_policy"]["cpu_tasks"])

        ci = sched.run_cpu_bootstrap_ci([80.0, 82.0, 85.0, 81.0, 84.0], n_resamples=600)
        assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]

        pt = sched.run_cpu_paired_test(
            [85.0, 88.0, 90.0, 86.0, 89.0, 87.0],
            [50.0, 52.0, 51.0, 49.0, 53.0, 50.0],
            n_permutations=600,
        )
        assert pt["mean_diff"] > 30.0
        assert pt["significant_at_0_05"] is True

        # Sequential forgetting matrix R[t][j]: task 0 dropped from 90 -> 60 (forgetting=30)
        R = [
            [90.0],
            [75.0, 88.0],
            [60.0, 80.0, 92.0],
        ]
        fm = compute_continual_forgetting_metrics(R)
        assert fm["avg_forgetting_pct"] == 19.0  # mean((90-60), (88-80)) = (30 + 8)/2 = 19.0
        assert fm["bwt_pct"] == -19.0
        assert 0.0 <= fm["retention_pct"] <= 100.0
    finally:
        sched.cleanup_gpu()
        sched.shutdown()


def test_fig10_long_context_stability_and_data_separation():
    res = run_figure10_context_usage_perplexity(
        context_lengths=(32, 64, 128, 256),
        train_steps=10,
        device="cpu",
        seed=42,
        preset_name="small_gpu",
    )
    assert res["data_origin"] == "measured_run"
    assert res["preset"] == "small_gpu"
    assert res["paper_reference_only"]["data_origin"] == "paper_reference_verbatim"

    hope_curve = res["perplexity_by_context_length"]["hope"]
    hope_stab = res["stability_diagnostics"]["hope"]
    # Must NOT explode to 80,000+ at ctx=256!
    assert hope_curve["ctx=256"] < 1000.0
    assert hope_stab["is_stable"] is True
    assert "ctx=256" in hope_stab["bootstrap_ci95_by_context"]


def test_fig6_continual_learning_forgetting_matrix_and_stats():
    res = run_figure6_class_incremental_learning(device="cpu", seed=42)
    assert res["data_origin"] == "measured_run"
    assert res["paper_reference_only"]["data_origin"] == "paper_reference_verbatim"

    dbp = res["datasets"]["DBpedia"]
    assert "forgetting_metrics" in dbp["HOPE"]
    assert "task_acc_matrix" in dbp["HOPE"]
    assert len(dbp["HOPE"]["task_acc_matrix"]) == 5
    # ICL window drops early tasks -> must show higher forgetting than HOPE
    assert dbp["ICL"]["forgetting_metrics"]["avg_forgetting_pct"] > dbp["HOPE"]["forgetting_metrics"]["avg_forgetting_pct"]
    assert "hope_vs_icl_final_tasks" in dbp["cpu_statistical_tests"]
