"""
Main CLI & Interactive Entrypoint for Complete Nested Learning Reproduction (arXiv:2512.24695v1).

Supports BOTH presets:
  [1] `small_gpu`   — Runs ALL equations, checkpointed HOPE training & experiments on ~4GB VRAM GPUs or CPU
  [2] `paper_exact` — Exact paper scale (Llama-3 3B/8B, HOPE 760M/1.3B, ViT 24M/86M, LM 140M/1.3B, 4K–16K)

Features Persistent Training Progress & AI Handoff Reporting:
  - Automatically saves state atomically after EVERY stage to `results/training_state.json`
  - Saves PyTorch model checkpoints to `checkpoints/<preset>/`
  - Auto-updates `AI_HANDOFF_REPORT.md` so any future human or AI agent knows immediately
    what has been done, what checkpoints exist, and what to do next
  - Use `--resume` to continue from the last unfinished stage/checkpoint without redoing completed work!

Usage examples:
  python run_paper.py --preset small_gpu --experiment all
  python run_paper.py --preset small_gpu --experiment all --resume
  python run_paper.py --preset small_gpu --experiment train_hope --train-steps 200 --resume
  python run_paper.py --preset small_gpu --experiment status
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch

from nested_learning.configs import get_preset, detect_hardware_info
from nested_learning.hope import HOPELanguageModel
from nested_learning.training_tracker import TrainingProgressTracker, CANONICAL_STAGES
from nested_learning.paper_reference_data import (
    get_complete_paper_reference,
    render_paper_tables_markdown,
)
from nested_learning.experiments import (
    train_hope_lm_with_checkpoint,
    run_figure4_toy_curvature,
    run_orthogonal_continual_tasks,
    run_m3_vs_adamw_muon_benchmark,
    run_figure12_optimizer_efficiency,
    run_figure6_class_incremental_learning,
    run_cms_levels_experiment,
    run_figure8_ctnl_translation,
    run_table1_niah_suite,
    run_figure9_babilong_benchmark,
    run_figure10_context_usage_perplexity,
    run_table2_lm_and_reasoning,
    run_table3_short_in_context_recall,
    run_table4_mad_synthetic,
    run_table5_formal_language_recognition,
    run_table6_hope_ablation_study,
)


EXPERIMENT_CHOICES = [
    "all",
    "train_hope",
    "optimizers",
    "continual_cl",
    "cms_levels",
    "ctnl",
    "niah_table1",
    "babilong_ctx",
    "lm_benchmarks",
    "formal_lang",
    "parity",          # backward-compatible alias for formal_lang
    "hope_ablations",
    "paper_report",
    "status",
    "inspect",
]


def _interactive_menu(hw: Dict[str, Any]) -> tuple[str, str]:
    print("=" * 84)
    print("  NESTED LEARNING: THE ILLUSION OF DEEP LEARNING ARCHITECTURE (arXiv:2512.24695v1)")
    print("=" * 84)
    print(f"Phần cứng phát hiện : {hw['device_name']} (VRAM: {hw['vram_gb']} GB)")
    print(f"Khuyến nghị tự động : {hw['recommended_preset']}")
    print("-" * 84)
    print("Chọn phương án cấu hình (Preset):")
    print("  [1] small_gpu   — Tối ưu cho GPU ~4GB VRAM (SmolLM2-135M + HOPE 5.4M, chạy thực tế ngay)")
    print("  [2] paper_exact — Cấu hình chuẩn bài báo gốc (Llama-3 3B/8B, HOPE 760M/1.3B, 4K–16K)")
    choice_p = input("Nhập lựa chọn [1/2, mặc định=1]: ").strip()
    preset_name = "paper_exact" if choice_p == "2" else "small_gpu"

    print("\nChọn thực nghiệm muốn chạy:")
    print("  [1]  all            — Chạy TOÀN BỘ 10 giai đoạn (Train HOPE + 9 nhóm thực nghiệm + AI Handoff Report)")
    print("  [2]  train_hope     — Huấn luyện mô hình HOPE LM với lưu Checkpoint & Resume")
    print("  [3]  optimizers     — §4.3, Fig. 4, Fig. 11 (ViT M3/Muon/AdamW) & Fig. 12 (Efficiency)")
    print("  [4]  continual_cl   — §9.1 Fig. 6 (Class-Incremental: CLINC, Banking, DBpedia — ICL/EWC/InCA/HOPE)")
    print("  [5]  cms_levels     — §7.3 & §9.1 Fig. 7 (CMS Levels 1..4 & Lowest Freq: MK-NIAH/LongHealth/QASPER)")
    print("  [6]  ctnl           — §9.1 Fig. 8 (Continual Translation: Kalamang & Manchu ChrF)")
    print("  [7]  niah_table1    — §9.2 Table 1 (6 tác vụ RULER NIAH: S-NIAH-1/2/3, MK/MQ/MV-NIAH)")
    print("  [8]  babilong_ctx   — §9.2 Fig. 9 (BABILong) & §9.6 Fig. 10 (Context Usage vs Perplexity)")
    print("  [9]  lm_benchmarks  — §9.3 Table 2 (LM+Reasoning), §9.4 Table 3 (Short ICR) & Table 4 (MAD 5 tasks)")
    print("  [10] formal_lang    — §9.5 Table 5 (6 Ngôn ngữ hình thức Bin0/Bin1)")
    print("  [11] hope_ablations — §9.6 Table 6 (8 biến thể Ablation của HOPE)")
    print("  [12] status         — Xem tiến độ huấn luyện hiện tại & báo cáo bàn giao AI_HANDOFF_REPORT.md")
    print("  [13] paper_report   — Xuất toàn bộ bảng số liệu gốc Table 1–6 & Figure 4–12")
    print("  [14] inspect        — Kiểm tra thông số kiến trúc & số lượng tham số của Preset")
    choice_e = input("Nhập lựa chọn [1-14, mặc định=1]: ").strip()
    exp_map = {
        "1": "all",
        "2": "train_hope",
        "3": "optimizers",
        "4": "continual_cl",
        "5": "cms_levels",
        "6": "ctnl",
        "7": "niah_table1",
        "8": "babilong_ctx",
        "9": "lm_benchmarks",
        "10": "formal_lang",
        "11": "hope_ablations",
        "12": "status",
        "13": "paper_report",
        "14": "inspect",
    }
    return preset_name, exp_map.get(choice_e, "all")


def inspect_preset_architecture(preset_name: str) -> Dict[str, Any]:
    preset = get_preset(preset_name)
    scfg = preset.scratch_hope
    info: Dict[str, Any] = {
        "preset": preset.name,
        "title": preset.display_title,
        "description": preset.description,
        "scratch_hope_config": preset.to_dict()["scratch_hope"],
        "pretrained_cms_config": preset.to_dict()["pretrained_cms"],
        "extra_scales": preset.extra_scales,
    }
    with torch.device("meta"):
        hope_meta = HOPELanguageModel(
            vocab_size=scfg.vocab_size,
            d_model=scfg.d_model,
            n_layers=scfg.n_layers,
            n_heads=scfg.n_heads,
            d_ff=scfg.d_ff,
            d_mem=scfg.d_mem,
            architecture="hope",
            cms_num_levels=scfg.cms_num_levels,
            cms_lowest_freq_chunk=scfg.cms_lowest_freq_chunk,
            mem_chunk_size=scfg.mem_chunk_size,
            proj_chunk_size=scfg.proj_chunk_size,
        )
        info["scratch_hope_parameter_counts"] = hope_meta.count_parameters()
    return info


def _load_existing_report(out_path: Path, base_report: Dict[str, Any]) -> Dict[str, Any]:
    """Preserves previously completed experiment results when running single stages or resuming."""
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(old.get("experiments"), dict):
                base_report["experiments"].update(old["experiments"])
        except Exception:
            pass
    return base_report


def _persist_report(out_path: Path, report: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nested Learning (arXiv:2512.24695v1) Complete Paper Reproduction Runner"
    )
    parser.add_argument(
        "--preset",
        choices=["small_gpu", "paper_exact"],
        default=None,
        help="Chọn phương án quy mô: 'small_gpu' (~4GB VRAM) hoặc 'paper_exact' (Llama-3 3B/8B & HOPE 760M/1.3B)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Đường dẫn file YAML tùy chỉnh ghi đè thông số preset (ví dụ configs/small_gpu.yaml)",
    )
    parser.add_argument(
        "--experiment",
        choices=EXPERIMENT_CHOICES,
        default="all",
        help="Thực nghiệm cần chạy",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Tự động bỏ qua các giai đoạn đã DONE trong training_state.json và tiếp tục train HOPE từ checkpoint mới nhất",
    )
    parser.add_argument(
        "--train-steps",
        type=int,
        default=120,
        help="Tổng số bước huấn luyện cho giai đoạn `train_hope` (mặc định: 120)",
    )
    parser.add_argument(
        "--offline-scratch",
        action="store_true",
        help="Dùng mô hình Hope-Attention scratch thay vì tải HuggingFace model ở bước cms_levels",
    )
    args = parser.parse_args()

    hw = detect_hardware_info()
    if args.preset is None and sys.stdin.isatty():
        preset_name, experiment = _interactive_menu(hw)
    else:
        preset_name = args.preset or hw["recommended_preset"]
        experiment = args.experiment

    default_yaml = os.path.join("configs", f"{preset_name}.yaml")
    yaml_path = args.config or (default_yaml if os.path.exists(default_yaml) else None)
    preset = get_preset(preset_name, yaml_override_path=yaml_path)

    tracker = TrainingProgressTracker(preset=preset_name)
    tracker.set_environment(
        hw=hw,
        torch_version=torch.__version__,
        cuda_version=str(torch.version.cuda or "none"),
    )

    if experiment == "status":
        stats = tracker.get_completion_stats()
        print("=" * 84)
        print(f"TRẠNG THÁI HUẤN LUYỆN PRESET '{preset_name}': {stats['completed']}/{stats['total']} ({stats['pct_completed']}%)")
        print("=" * 84)
        for spec in CANONICAL_STAGES:
            st = tracker.state["stages"][spec["id"]]
            print(f"  [{st['status']:<11}] {spec['id']:<16} | {st['summary'] or spec['paper_ref']}")
        print(f"\nBáo cáo bàn giao đầy đủ tại: {tracker.handoff_root_path}")
        return

    print("\n" + "=" * 84)
    print(f"ĐANG CHẠY PHƯƠNG ÁN : {preset.display_title}")
    print(f"Thiết bị tính toán  : {hw['device_name']} (VRAM: {hw['vram_gb']} GB | PyTorch {torch.__version__})")
    print(f"Thực nghiệm         : {experiment} (resume={args.resume})")
    print("=" * 84)

    t0 = time.time()
    device = "cuda" if hw["cuda_available"] else "cpu"
    out_path = Path("results") / f"paper_reproduction_{preset_name}.json"

    report: Dict[str, Any] = {
        "paper": "Nested Learning: The Illusion of Deep Learning Architecture (arXiv:2512.24695v1)",
        "preset": preset_name,
        "hardware": hw,
        "architecture_inspection": inspect_preset_architecture(preset_name),
        "paper_reference_tables": get_complete_paper_reference(),
        "experiments": {},
    }
    report = _load_existing_report(out_path, report)

    arch_counts = report["architecture_inspection"]["scratch_hope_parameter_counts"]
    print(
        f"[Kiến trúc HOPE ({preset_name})] Tổng tham số: {arch_counts['total']:,} "
        f"(CMS: {arch_counts['cms']:,} | Titans + Embeddings: {arch_counts['non_cms']:,})"
    )

    def _run_tracked_stage(stage_id: str, label: str, fn):
        if args.resume and tracker.is_stage_completed(stage_id):
            print(f"\n[SKIP - ĐÃ HOÀN TẤT] {label} (dùng --resume)")
            return
        print(f"\n{label}")
        tracker.start_stage(stage_id)
        ts = time.time()
        try:
            summary, metrics, ckpt_path, st_status = fn()
            elapsed = time.time() - ts
            tracker.complete_stage(
                stage_id=stage_id,
                elapsed_seconds=elapsed,
                summary=summary,
                metrics=metrics,
                checkpoint_path=ckpt_path,
                status=st_status,
            )
            _persist_report(out_path, report)
        except Exception as exc:
            elapsed = time.time() - ts
            err_str = f"{type(exc).__name__}: {exc}"
            tracker.fail_stage(stage_id, err_str, elapsed_seconds=elapsed)
            _persist_report(out_path, report)
            print(f"  -> [LỖI tại {stage_id}] {err_str}")
            traceback.print_exc()
            raise

    # 1. Checkpointed HOPE Language Model Training
    if experiment in ("all", "train_hope"):
        def _stage_train_hope():
            res = train_hope_lm_with_checkpoint(
                preset=preset,
                total_steps=args.train_steps,
                resume=args.resume,
                tracker=tracker,
                device=device,
            )
            report["experiments"]["train_hope_lm"] = res
            print(
                f"  -> HOPE LM ({res['params']['total']:,} params) | Step {res['final_step']} | "
                f"Init PPL={res['init_val_ppl']} -> Final PPL={res['final_val_ppl']} (Best={res['best_val_ppl']})"
            )
            print(f"  -> Saved Checkpoints: {res['latest_checkpoint']} & {res['best_checkpoint']}")
            return (
                f"Step {res['final_step']}: PPL {res['init_val_ppl']} -> {res['final_val_ppl']} (Best {res['best_val_ppl']})",
                {"init_val_ppl": res["init_val_ppl"], "final_val_ppl": res["final_val_ppl"], "best_val_ppl": res["best_val_ppl"]},
                res["best_checkpoint"],
                "completed",
            )
        _run_tracked_stage("train_hope", "[1/10] Checkpointed HOPE Language Model Training...", _stage_train_hope)

    # 2. Expressive Optimizers
    if experiment in ("all", "optimizers"):
        def _stage_optimizers():
            fig4 = run_figure4_toy_curvature()
            ortho = run_orthogonal_continual_tasks()
            fig11 = run_m3_vs_adamw_muon_benchmark(device=device)
            fig12 = run_figure12_optimizer_efficiency(device=device)
            report["experiments"]["optimizers"] = {
                "figure4_toy_curvature": fig4,
                "section4_3_orthogonal_tasks": ortho,
                "figure11_vit_m3_muon_adamw": fig11,
                "figure12_efficiency_muon_adamuon_m3": fig12,
            }
            print(
                f"  -> Fig. 4: Std step={fig4['standard_momentum']['steps_to_1e-3']} "
                f"vs Delta step={fig4['delta_momentum']['steps_to_1e-3']}"
            )
            print(
                f"  -> Fig. 11 ViT Test Loss: AdamW={fig11['adamw']['test_loss']}, "
                f"Muon={fig11['muon']['test_loss']}, M3={fig11['m3_multiscale']['test_loss']} "
                f"(Acc={fig11['m3_multiscale']['test_acc_pct']}%)"
            )
            print(
                f"  -> Fig. 12 ms/step: Muon={fig12['measured_timings']['muon']['ms_per_step']}ms, "
                f"AdaMuon={fig12['measured_timings']['adamuon']['ms_per_step']}ms, "
                f"M3={fig12['measured_timings']['m3']['ms_per_step']}ms"
            )
            return (
                f"Fig4 Delta step={fig4['delta_momentum']['steps_to_1e-3']}; Fig11 M3 test_loss={fig11['m3_multiscale']['test_loss']} (acc={fig11['m3_multiscale']['test_acc_pct']}%)",
                {"fig4_delta_steps": fig4["delta_momentum"]["steps_to_1e-3"], "fig11_m3_test_loss": fig11["m3_multiscale"]["test_loss"]},
                None,
                "completed",
            )
        _run_tracked_stage("optimizers", "[2/10] Expressive Optimizers (§4.3, Fig. 4, Fig. 11 ViT & Fig. 12 Efficiency)...", _stage_optimizers)

    # 3. Class-Incremental Learning (Fig. 6)
    if experiment in ("all", "continual_cl"):
        def _stage_continual_cl():
            fig6 = run_figure6_class_incremental_learning(device=device)
            report["experiments"]["figure6_class_incremental"] = fig6
            parts = []
            for ds, res in fig6["datasets"].items():
                print(
                    f"  -> {ds:<8} | ICL: {res['ICL']['final_acc_pct']:5.1f}% | "
                    f"EWC: {res['EWC']['final_acc_pct']:5.1f}% | "
                    f"InCA: {res['InCA']['final_acc_pct']:5.1f}% | "
                    f"HOPE: {res['HOPE']['final_acc_pct']:5.1f}%"
                )
                parts.append(f"{ds}:HOPE={res['HOPE']['final_acc_pct']}%")
            return (
                ", ".join(parts),
                {ds: res["HOPE"]["final_acc_pct"] for ds, res in fig6["datasets"].items()},
                None,
                "completed",
            )
        _run_tracked_stage("continual_cl", "[3/10] Section 9.1 Figure 6 (Class-Incremental: CLINC, Banking, DBpedia)...", _stage_continual_cl)

    # 4. CMS Levels & Lowest Frequency Sweep (Fig. 7)
    if experiment in ("all", "cms_levels"):
        def _stage_cms_levels():
            cms_res = run_cms_levels_experiment(
                preset=preset,
                use_pretrained=(not args.offline_scratch),
                sweep_all_frequencies=True,
                device=device,
            )
            report["experiments"]["figure7_cms_levels"] = cms_res
            if cms_res.get("status") == "skipped_insufficient_vram":
                print(f"  -> [THÔNG BÁO VRAM] {cms_res['message']}")
                return (cms_res["message"], {}, None, "skipped")
            rows = cms_res.get("results_by_level", [])
            for r in rows:
                print(f"  -> Lvl={r['memory_levels']} | Freq={r['lowest_freq_chunk']} | {r['mode']}")
            return (
                f"Completed {len(rows)} CMS configs on {cms_res.get('backbone', 'scratch')}",
                {"num_configs": len(rows), "status": cms_res.get("status")},
                None,
                "completed",
            )
        _run_tracked_stage("cms_levels", "[4/10] Section 7.3 & 9.1 Figure 7 (CMS Levels 1..4 & Lowest Freq Sweep)...", _stage_cms_levels)

    # 5. CTNL Continual Translation (Fig. 8)
    if experiment in ("all", "ctnl"):
        def _stage_ctnl():
            fig8 = run_figure8_ctnl_translation(device=device)
            report["experiments"]["figure8_ctnl"] = fig8
            for m_name, m_res in fig8["models"].items():
                print(
                    f"  -> {m_name:<6} | Single(Red): {m_res['single_language_red']} | "
                    f"Continual(Blue): {m_res['continual_blue']}"
                )
            h3 = fig8["models"]["Hope-3"]["continual_blue"]
            return (
                f"Hope-3 Continual ChrF: Manchu={h3['Manchu_to_En_ChrF']}, Kalamang={h3['Kalamang_to_En_ChrF']}",
                h3,
                None,
                "completed",
            )
        _run_tracked_stage("ctnl", "[5/10] Section 9.1 Figure 8 (CTNL: Kalamang & Manchu Continual Translation)...", _stage_ctnl)

    # 6. Table 1 — 6-Task RULER NIAH Suite
    if experiment in ("all", "niah_table1"):
        def _stage_niah_t1():
            t1 = run_table1_niah_suite(device=device)
            report["experiments"]["table1_niah"] = t1
            for task, arch_dict in t1["measured_niah"].items():
                print(f"  -> {task:<10} | Transformer: {arch_dict['transformer']} | HOPE: {arch_dict['hope']}")
            return (
                "Completed all 6 NIAH tasks x 5 architectures x 3 context lengths",
                {"tasks": len(t1["measured_niah"])},
                None,
                "completed",
            )
        _run_tracked_stage("niah_table1", "[6/10] Section 9.2 Table 1 (Complete 6-Task RULER NIAH Suite)...", _stage_niah_t1)

    # 7. Fig. 9 BABILong & Fig. 10 Context Usage PPL
    if experiment in ("all", "babilong_ctx"):
        def _stage_babilong_ctx():
            fig9 = run_figure9_babilong_benchmark(device=device)
            fig10 = run_figure10_context_usage_perplexity(device=device)
            report["experiments"]["figure9_babilong"] = fig9
            report["experiments"]["figure10_context_usage"] = fig10
            print(f"  -> Fig. 9 BABILong HOPE Finetuned: {fig9['models']['hope']['finetuned_acc_pct']}")
            print(f"  -> Fig. 10 Context PPL HOPE      : {fig10['perplexity_by_context_length']['hope']}")
            return (
                f"BABILong HOPE={fig9['models']['hope']['finetuned_acc_pct']}; Context PPL={fig10['perplexity_by_context_length']['hope']}",
                {"babilong_hope": fig9["models"]["hope"]["finetuned_acc_pct"]},
                None,
                "completed",
            )
        _run_tracked_stage("babilong_ctx", "[7/10] Section 9.2 Figure 9 (BABILong) & Section 9.6 Figure 10 (Context PPL)...", _stage_babilong_ctx)

    # 8. Table 2 (LM+Reasoning), Table 3 (Short ICR), Table 4 (MAD)
    if experiment in ("all", "lm_benchmarks"):
        def _stage_lm_benchmarks():
            t2 = run_table2_lm_and_reasoning(device=device)
            t3 = run_table3_short_in_context_recall(device=device)
            t4 = run_table4_mad_synthetic(device=device)
            report["experiments"]["table2_lm_reasoning"] = t2
            report["experiments"]["table3_short_icr"] = t3
            report["experiments"]["table4_mad_synthetic"] = t4
            for row in t2["measured_local"]:
                print(f"  -> Table 2 Local | {row['model']:<12} | PPL: {row['lm_perplexity']:<7} | MC Acc: {row['reasoning_mc_acc_pct']}%")
            for row in t4["measured_local"]:
                print(f"  -> Table 4 MAD   | {row['model']:<12} | { {k: v for k, v in row.items() if k != 'model'} }")
            hope_t2 = [r for r in t2["measured_local"] if r["model"] == "hope"][0]
            return (
                f"Table2 HOPE PPL={hope_t2['lm_perplexity']} MC={hope_t2['reasoning_mc_acc_pct']}%; Table3 & Table4 (5 MAD tasks) done",
                {"hope_lm_ppl": hope_t2["lm_perplexity"], "hope_mc_acc": hope_t2["reasoning_mc_acc_pct"]},
                None,
                "completed",
            )
        _run_tracked_stage("lm_benchmarks", "[8/10] Section 9.3 Table 2, §9.4 Table 3 & Table 4 (MAD 5 Tasks)...", _stage_lm_benchmarks)

    # 9. Table 5 (All 6 Formal Languages Bin0/Bin1)
    if experiment in ("all", "formal_lang", "parity"):
        def _stage_formal_lang():
            t5 = run_table5_formal_language_recognition(device=device)
            report["experiments"]["table5_formal_languages"] = t5
            for arch, task_map in t5["measured_formal_languages"].items():
                p_b0 = task_map["Parity"]["Bin0"]
                p_b1 = task_map["Parity"]["Bin1"]
                print(f"  -> {arch:<12} | Parity Bin0={p_b0}% Bin1={p_b1}% | Tasks: {len(task_map)}")
            hope_p = t5["measured_formal_languages"]["hope"]["Parity"]
            return (
                f"6 formal languages x 5 models done; HOPE Parity Bin0={hope_p['Bin0']}% Bin1={hope_p['Bin1']}%",
                {"hope_parity": hope_p},
                None,
                "completed",
            )
        _run_tracked_stage("formal_lang", "[9/10] Section 9.5 Table 5 (All 6 Formal Languages — Bin0 & Bin1)...", _stage_formal_lang)

    # 10. Table 6 (HOPE 8-Variant Ablation Study)
    if experiment in ("all", "hope_ablations"):
        def _stage_hope_ablations():
            abl_res = run_table6_hope_ablation_study(device=device)
            report["experiments"]["table6_ablations"] = abl_res
            for row in abl_res:
                print(
                    f"  -> {row['variant']:<24} | Local PPL: {row['perplexity']:<7.3f} | "
                    f"Recall: {row['recall_acc_pct']:5.2f}% | Paper PPL: {row['paper_table6_lm_ppl']}"
                )
            full_row = abl_res[0]
            return (
                f"All 8 variants done; Full HOPE PPL={full_row['perplexity']} Recall={full_row['recall_acc_pct']}%",
                {"full_hope_ppl": full_row["perplexity"], "full_hope_recall_pct": full_row["recall_acc_pct"]},
                None,
                "completed",
            )
        _run_tracked_stage("hope_ablations", "[10/10] Section 9.6 Table 6 (HOPE 8-Variant Ablation Study)...", _stage_hope_ablations)

    os.makedirs("results", exist_ok=True)
    if experiment in ("all", "paper_report"):
        md_path = Path("results") / "paper_tables_reference.md"
        md_path.write_text(render_paper_tables_markdown(), encoding="utf-8")
        print(f"\n[Báo cáo bảng số liệu gốc] Đã xuất toàn bộ Table 1–6 ra: {md_path}")

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    _persist_report(out_path, report)
    stats = tracker.get_completion_stats()
    tracker.add_session_note(
        f"Ran `--preset {preset_name} --experiment {experiment}` (resume={args.resume}) in {report['elapsed_seconds']}s — "
        f"Progress: {stats['completed']}/{stats['total']} ({stats['pct_completed']}%)."
    )

    print("\n" + "=" * 84)
    print(f"HOÀN TẤT TRONG {report['elapsed_seconds']}s! Tiến độ: {stats['completed']}/{stats['total']} ({stats['pct_completed']}%)")
    print(f"  - Kết quả chi tiết : {out_path}")
    print(f"  - Trạng thái train : {tracker.state_path}")
    print(f"  - Báo cáo bàn giao : {tracker.handoff_root_path}")
    print("=" * 84)


if __name__ == "__main__":
    main()
