"""
Main CLI & Interactive Entrypoint for Nested Learning Reproduction (arXiv:2512.24695v1).

Supports BOTH presets requested by the user:
  [1] `small_gpu`   — Runs all equations & experiments end-to-end on ~4GB VRAM GPUs (RTX 3050 / GTX 1650 Ti) or CPU
  [2] `paper_exact` — Exact paper scale (Llama-3 3B/8B, HOPE 760M/1.3B, Lowest Freq 512/2K/8K, 4K-16K context)

Usage examples:
  # Interactive mode (prompts user to select preset & experiment):
  python run_paper.py

  # Non-interactive CLI mode:
  python run_paper.py --preset small_gpu --experiment all
  python run_paper.py --preset paper_exact --experiment inspect
  python run_paper.py --preset small_gpu --experiment optimizers
  python run_paper.py --preset small_gpu --experiment cms_levels
  python run_paper.py --preset small_gpu --experiment hope_ablations
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from nested_learning.configs import PRESETS, get_preset, detect_hardware_info
from nested_learning.hope import HOPELanguageModel
from nested_learning.experiments import (
    run_figure4_toy_curvature,
    run_orthogonal_continual_tasks,
    run_m3_vs_adamw_muon_benchmark,
    run_cms_levels_experiment,
    run_table5_parity_state_tracking,
    run_table6_hope_ablation_study,
)


def _interactive_menu(hw: Dict[str, Any]) -> tuple[str, str]:
    print("=" * 80)
    print("  NESTED LEARNING: THE ILLUSION OF DEEP LEARNING ARCHITECTURE (arXiv:2512.24695v1)")
    print("=" * 80)
    print(f"Phần cứng phát hiện : {hw['device_name']} (VRAM: {hw['vram_gb']} GB)")
    print(f"Khuyến nghị tự động : {hw['recommended_preset']}")
    print("-" * 80)
    print("Chọn phương án cấu hình (Preset):")
    print("  [1] small_gpu   — Tối ưu cho GPU ~4GB VRAM (SmolLM2-135M + HOPE nhỏ, chạy thực tế ngay)")
    print("  [2] paper_exact — Cấu hình chuẩn bài báo gốc (Llama-3 3B/8B, HOPE 760M/1.3B, 4K–16K)")
    choice_p = input("Nhập lựa chọn [1/2, mặc định=1]: ").strip()
    preset_name = "paper_exact" if choice_p == "2" else "small_gpu"

    print("\nChọn thực nghiệm muốn chạy:")
    print("  [1] all            — Chạy toàn bộ các thực nghiệm của bài báo")
    print("  [2] optimizers     — Section 4.3, 4.4 (Fig. 4), 4.5 (DGD) & Section 9.7 (M3 vs Muon/AdamW)")
    print("  [3] cms_levels     — Section 7.3 & Section 9.1 (Fig. 7: CMS Levels 1..4 trên QASPER & MK-NIAH)")
    print("  [4] parity         — Section 9.5 (Table 5: State-Tracking Formal Language Parity)")
    print("  [5] hope_ablations — Section 9.6 (Table 6: 8 biến thể Ablation của HOPE)")
    print("  [6] inspect        — Kiểm tra thông số kiến trúc & số lượng tham số của Preset đã chọn")
    choice_e = input("Nhập lựa chọn [1-6, mặc định=1]: ").strip()
    exp_map = {
        "1": "all",
        "2": "optimizers",
        "3": "cms_levels",
        "4": "parity",
        "5": "hope_ablations",
        "6": "inspect",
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
    # Instantiate on meta device (zero RAM/VRAM cost even for 760M / 1.3B!) to verify exact parameter counts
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


import torch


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
        choices=["all", "optimizers", "cms_levels", "parity", "hope_ablations", "inspect"],
        default="all",
        help="Thực nghiệm cần chạy",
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

    print("\n" + "=" * 80)
    print(f"ĐANG CHẠY PHƯƠNG ÁN : {preset.display_title}")
    print(f"Thiết bị tính toán  : {hw['device_name']} (VRAM: {hw['vram_gb']} GB)")
    print(f"Thực nghiệm         : {experiment}")
    print("=" * 80)

    t0 = time.time()
    device = "cuda" if hw["cuda_available"] else "cpu"
    report: Dict[str, Any] = {
        "paper": "Nested Learning: The Illusion of Deep Learning Architecture (arXiv:2512.24695v1)",
        "preset": preset_name,
        "hardware": hw,
        "architecture_inspection": inspect_preset_architecture(preset_name),
        "experiments": {},
    }

    arch_counts = report["architecture_inspection"]["scratch_hope_parameter_counts"]
    print(
        f"[Kiến trúc HOPE ({preset_name})] Tổng tham số: {arch_counts['total']:,} "
        f"(CMS: {arch_counts['cms']:,} | Titans + Embeddings: {arch_counts['non_cms']:,})"
    )

    if experiment in ("all", "optimizers"):
        print("\n[1/4] Đang chạy thực nghiệm Expressive Optimizers (Fig. 4, Section 4.3 & Section 9.7 M3)...")
        fig4 = run_figure4_toy_curvature()
        ortho = run_orthogonal_continual_tasks()
        m3_res = run_m3_vs_adamw_muon_benchmark(device=device)
        report["experiments"]["optimizers"] = {
            "figure4_toy_curvature": fig4,
            "section4_3_orthogonal_tasks": ortho,
            "section9_7_m3_benchmark": m3_res,
        }
        print(
            f"  -> Fig. 4 Toy psi(r,theta): Standard Momentum hội tụ bước {fig4['standard_momentum']['steps_to_1e-3']} "
            f"(loss={fig4['standard_momentum']['final_loss']}), "
            f"Delta Momentum hội tụ bước {fig4['delta_momentum']['steps_to_1e-3']} "
            f"(loss={fig4['delta_momentum']['final_loss']})"
        )
        print(
            f"  -> Section 9.7 ViT Test Loss: AdamW={m3_res['adamw']['test_loss']}, "
            f"Muon={m3_res['muon_single_scale']['test_loss']}, "
            f"M3={m3_res['m3_multiscale']['test_loss']} (Acc={m3_res['m3_multiscale']['test_acc_pct']}%)"
        )

    if experiment in ("all", "parity"):
        print("\n[2/4] Đang chạy thực nghiệm Section 9.5 Table 5 (Formal Language State-Tracking: Parity)...")
        parity_res = run_table5_parity_state_tracking(device=device)
        report["experiments"]["table5_parity"] = parity_res
        print(
            f"  -> Transformer++ Final-State Acc: {parity_res['transformer']['final_state_acc_pct']}% | "
            f"HOPE Final-State Acc: {parity_res['hope']['final_state_acc_pct']}%"
        )

    if experiment in ("all", "hope_ablations"):
        print("\n[3/4] Đang chạy thực nghiệm Section 9.6 Table 6 (HOPE 8-Variant Ablation Study)...")
        abl_res = run_table6_hope_ablation_study(device=device)
        report["experiments"]["table6_ablations"] = abl_res
        for row in abl_res:
            print(
                f"  -> {row['variant']:<24} | PPL: {row['perplexity']:<7.3f} | Recall Acc: {row['recall_acc_pct']:5.2f}%"
            )

    if experiment in ("all", "cms_levels"):
        print("\n[4/4] Đang chạy thực nghiệm Section 7.3 & 9.1 Figure 7 (CMS Memory Levels 1..4)...")
        cms_res = run_cms_levels_experiment(
            preset=preset,
            use_pretrained=(not args.offline_scratch),
            device=device,
        )
        report["experiments"]["figure7_cms_levels"] = cms_res
        if cms_res.get("status") == "skipped_insufficient_vram":
            print(f"  -> [THÔNG BÁO VRAM] {cms_res['message']}")
        else:
            for r in cms_res.get("results_by_level", []):
                print(f"  -> Levels={r['memory_levels']} | Info: {r}")

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    os.makedirs("results", exist_ok=True)
    out_path = Path("results") / f"paper_reproduction_{preset_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"HOÀN TẤT TRONG {report['elapsed_seconds']}s! Kết quả chi tiết đã lưu tại: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
