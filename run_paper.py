"""
Main CLI Entrypoint for 100% REAL Heterogeneous CPU + GPU Nested Learning Reproduction
(arXiv:2512.24695v1).

Workload Split:
- CPU (ThreadPoolExecutor + Pinned Host RAM): Concurrent HuggingFace streaming (7 official datasets),
  BPE tokenization, sequence packing, Fig. 4 & §4.3 math tasks, JSON/Report persistence.
- GPU (CUDA + Ampere TF32): HOPE & Baseline pre-training, live checkpoint inference, real WikiText-2
  Context PPL, real 8-variant Ablations, SmolLM2-135M + CMS on QASPER/SQuAD/BABILong/DBpedia-14,
  ViT/LM optimizer benchmarks, Formal Languages (Table 5), and MAD (Table 4).

Usage:
  python run_paper.py --preset small_gpu --experiment all --fresh --train-steps 160
  python run_paper.py --preset small_gpu --experiment all --resume
  python run_paper.py --preset small_gpu --experiment status
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, Any, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch

from nested_learning.configs import get_preset, detect_hardware_info
from nested_learning.compute_scheduler import ComputeScheduler
from nested_learning.hardware_planner import (
    scan_machine_hardware,
    detect_existing_checkpoints,
    build_adaptive_training_plan,
    format_hardware_plan_report,
    save_hardware_plan,
)
from nested_learning.hope import HOPELanguageModel
from nested_learning.training_tracker import TrainingProgressTracker, CANONICAL_STAGES
from nested_learning.paper_reference_data import (
    get_complete_paper_reference,
    render_paper_tables_markdown,
)
from nested_learning.experiments import (
    prepare_real_lm_corpus_on_cpu,
    run_real_pretrain_and_wikitext,
    run_live_checkpoint_inference_action,
    run_real_context_usage_fig10,
    run_real_table6_ablations,
    run_real_qasper_cms,
    run_real_squad_and_babilong,
    run_real_dbpedia_continual_learning,
    run_real_figure12_optimizer_efficiency,
    run_figure4_toy_curvature,
    run_orthogonal_continual_tasks,
    run_m3_vs_adamw_muon_benchmark,
    run_table4_mad_synthetic,
    run_table5_formal_language_recognition,
)


EXPERIMENT_CHOICES = [
    "all",
    "improved_suite",
    "lm_suite",
    "scan",
    "real_pretrain",
    "live_action",
    "real_context_ppl",
    "hope_ablations",
    "real_qasper",
    "real_squad_babilong",
    "real_dbpedia",
    "optimizers",
    "formal_lang",
    "mad_table4",
    "paper_report",
    "status",
    "inspect",
]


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


def _load_existing_report(out_path: Path, base_report: Dict[str, Any], fresh: bool) -> Dict[str, Any]:
    if not fresh and out_path.exists():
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


def _cleanup_old_synthetic_artifacts(preset_name: str) -> None:
    """Removes legacy synthetic checkpoints when starting a 100% fresh real-data re-train."""
    ckpt_dir = Path("checkpoints") / preset_name
    for legacy_name in ("hope_lm_latest.pt", "hope_lm_best.pt", "hope_lm_real_latest.pt", "hope_lm_real_best.pt", "transformer_real_best.pt"):
        p = ckpt_dir / legacy_name
        if p.exists():
            p.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nested Learning (arXiv:2512.24695v1) 100%% Real CPU+GPU Training & Benchmark Runner"
    )
    parser.add_argument("--preset", choices=["small_gpu", "paper_exact"], default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--experiment", choices=EXPERIMENT_CHOICES, default="all")
    parser.add_argument("--mode", choices=["improved", "baseline"], default="improved", help="Chế độ thuật toán: improved (SA-CMS-HOPE + EA-Titans + Warmup/Cosine + Dropout) hoặc baseline (bản gốc)")
    parser.add_argument("--resume", action="store_true", help="Bỏ qua các giai đoạn đã DONE và tiếp tục từ checkpoint (tự mở rộng step nếu máy mới mạnh hơn)")
    parser.add_argument("--fresh", action="store_true", help="Xóa toàn bộ kết quả/checkpoint cũ và train lại 100%% thực từ đầu")
    parser.add_argument("--scan-only", action="store_true", help="Chỉ quét CPU/GPU/RAM máy hiện tại và đề xuất phương án train, chưa chạy training")
    parser.add_argument("--train-steps", type=int, default=None, help="Ghi đè số bước huấn luyện HOPE (mặc định tự chọn theo kết quả quét CPU/GPU)")
    parser.add_argument("--batch-size", type=int, default=None, help="Ghi đè batch_size (mặc định tự chọn theo VRAM trống thực tế)")
    parser.add_argument("--seq-len", type=int, default=None, help="Ghi đè độ dài chuỗi token seq_len (mặc định tự chọn theo GPU)")
    args = parser.parse_args()

    # BƯỚC 0 (BẮT BUỘC TRÊN MỌI MÁY): Quét phần cứng CPU/RAM/GPU thực tế & lập phương án phù hợp
    scanned_hw = scan_machine_hardware()
    existing_ckpts = detect_existing_checkpoints()
    hw_plan = build_adaptive_training_plan(
        hw=scanned_hw,
        existing_checkpoints=existing_ckpts,
        preset_override=args.preset,
        resume=args.resume,
        fresh=args.fresh,
        user_train_steps=args.train_steps,
        user_batch_size=args.batch_size,
        user_seq_len=args.seq_len,
    )
    plan_file = save_hardware_plan(hw_plan)
    print("\n" + format_hardware_plan_report(hw_plan), flush=True)

    experiment = args.experiment
    if args.scan_only or experiment == "scan":
        print(f"\n[SCAN COMPLETE] Đã lưu cấu hình quét phần cứng tại: {plan_file}")
        return

    hw = detect_hardware_info()
    preset_name = hw_plan["selected_preset"]
    tp = hw_plan["training_params"]
    resolved_train_steps = int(tp["train_steps"])
    resolved_baseline_steps = int(tp["baseline_steps"])
    resolved_batch_size = int(tp["batch_size"])
    resolved_seq_len = int(tp["seq_len"])
    corpus_cfg = tp["corpus"]

    default_yaml = os.path.join("configs", f"{preset_name}.yaml")
    yaml_path = args.config or (default_yaml if os.path.exists(default_yaml) else None)
    preset = get_preset(preset_name, yaml_override_path=yaml_path)

    scheduler = ComputeScheduler(hardware_plan=hw_plan)

    if args.fresh:
        _cleanup_old_synthetic_artifacts(preset_name)

    tracker = TrainingProgressTracker(preset=preset_name, fresh=args.fresh)
    tracker.set_environment(
        hw=hw,
        torch_version=torch.__version__,
        cuda_version=str(torch.version.cuda or "none"),
        compute_split=scheduler.summary_dict(),
    )

    if experiment == "status":
        stats = tracker.get_completion_stats()
        print("=" * 88)
        print(f"TRẠNG THÁI 100% REAL TRAINING '{preset_name}': {stats['completed']}/{stats['total']} ({stats['pct_completed']}%)")
        print("=" * 88)
        for spec in CANONICAL_STAGES:
            st = tracker.state["stages"][spec["id"]]
            print(f"  [{st['status']:<10}] {spec['id']:<24} | {spec['compute']:<36} | {st['summary'] or '—'}")
        print(f"\nBáo cáo bàn giao đầy đủ tại: {tracker.handoff_root_path}")
        scheduler.shutdown()
        return

    print("\n" + "=" * 88)
    print(f"PHƯƠNG ÁN         : {preset.display_title}")
    print(f"PHÂN HẠNG MÁY     : {hw_plan['tier_label']} (precision={tp['precision']}, batch={resolved_batch_size}, seq={resolved_seq_len})")
    print(f"PHÂN BỔ CPU / GPU : CPU {scheduler.cpu_physical} nhân ({scheduler.cpu_workers} workers, {scheduler.ram_total_gb}GB RAM) + GPU {scheduler.gpu_name} ({scheduler.vram_total_gb}GB VRAM)")
    print(f"CHÍNH SÁCH DỮ LIỆU: 100% REAL (7 HuggingFace Datasets + Chuẩn bài báo, ZERO ảo hóa)")
    print(f"THỰC NGHIỆM       : {experiment} (fresh={args.fresh}, resume={args.resume}, steps={resolved_train_steps})")
    print("=" * 88)

    t0 = time.time()
    out_path = Path("results") / f"paper_reproduction_{preset_name}.json"

    report: Dict[str, Any] = {
        "paper": "Nested Learning: The Illusion of Deep Learning Architecture (arXiv:2512.24695v1)",
        "preset": preset_name,
        "data_policy": "100% REAL HuggingFace Datasets & Exact Paper Benchmarks (ZERO synthetic/mock text)",
        "hardware": hw,
        "hardware_plan": hw_plan,
        "compute_split": scheduler.summary_dict(),
        "architecture_inspection": inspect_preset_architecture(preset_name),
        "paper_reference_tables": get_complete_paper_reference(),
        "experiments": {},
    }
    report = _load_existing_report(out_path, report, fresh=args.fresh)

    # Shared CPU-prepared pinned real corpus (loaded once on CPU threads & reused cleanly by Stages 1,2,3,4,8!)
    shared_corpus: Optional[Dict[str, Any]] = None
    needs_lm_corpus = experiment in ("all", "improved_suite", "lm_suite", "real_pretrain", "live_action", "real_context_ppl", "hope_ablations", "optimizers")
    if needs_lm_corpus:
        print(
            f"\n[CPU Prefetch] Đang stream & đóng gói song song TinyStories ({corpus_cfg['n_tinystories']}) + "
            f"FineWeb-Edu ({corpus_cfg['n_fineweb']}) + WikiText-2 ({corpus_cfg['n_wikitext_val']}) (seq_len={resolved_seq_len})...",
            flush=True,
        )
        shared_corpus = prepare_real_lm_corpus_on_cpu(
            scheduler=scheduler,
            seq_len=resolved_seq_len,
            n_tinystories=int(corpus_cfg["n_tinystories"]),
            n_fineweb=int(corpus_cfg["n_fineweb"]),
            n_wikitext_val=int(corpus_cfg["n_wikitext_val"]),
        )
        print(
            f"  -> [CPU Done in {shared_corpus['cpu_prep_seconds']}s] "
            f"Train={shared_corpus['token_counts']['train_tokens']:,} toks | "
            f"Holdout={shared_corpus['token_counts']['holdout_tokens']:,} toks | "
            f"WikiText-2 Val={shared_corpus['token_counts']['wikitext2_val_tokens']:,} toks",
            flush=True,
        )

    def _run_tracked_stage(stage_id: str, label: str, compute_role: str, fn, force_run: bool = False):
        if args.resume and not args.fresh and not force_run and tracker.is_stage_completed(stage_id):
            print(f"\n[SKIP - ĐÃ HOÀN TẤT] {label} (dùng --resume)")
            return
        print(f"\n{label}  [{compute_role}]", flush=True)
        tracker.start_stage(stage_id)
        ts = time.time()
        try:
            with scheduler.profile_stage(compute_role) as tel:
                summary, metrics, ckpt_path, st_status = fn()
            elapsed = time.time() - ts
            tracker.complete_stage(
                stage_id=stage_id,
                elapsed_seconds=elapsed,
                summary=summary,
                metrics=metrics,
                telemetry=tel,
                checkpoint_path=ckpt_path,
                status=st_status,
            )
            _persist_report(out_path, report)
            print(
                f"  -> [Telemetry] {tel['wall_seconds']}s | CPU {tel['cpu_percent']}% | "
                f"RAM {tel['ram_rss_mb']} MB | GPU Peak VRAM {tel['gpu_peak_vram_mb']} MB",
                flush=True,
            )
        except Exception as exc:
            elapsed = time.time() - ts
            err_str = f"{type(exc).__name__}: {exc}"
            tracker.fail_stage(stage_id, err_str, elapsed_seconds=elapsed)
            _persist_report(out_path, report)
            print(f"  -> [LỖI tại {stage_id}] {err_str}")
            traceback.print_exc()
            raise

    # 1. Real Pre-training (HOPE + Baselines on TinyStories + FineWeb-Edu -> WikiText-2)
    if experiment in ("all", "improved_suite", "lm_suite", "real_pretrain"):
        prev_ckpt_step = int(existing_ckpts.get(preset_name, {}).get("step", 0))
        needs_extend_steps = bool(args.resume and not args.fresh and resolved_train_steps > prev_ckpt_step)
        def _s1():
            res = run_real_pretrain_and_wikitext(
                preset=preset,
                scheduler=scheduler,
                corpus=shared_corpus,
                total_steps=resolved_train_steps,
                baseline_steps=resolved_baseline_steps,
                batch_size=resolved_batch_size,
                seq_len=resolved_seq_len,
                resume=(args.resume and not args.fresh),
                tracker=tracker,
                mode=args.mode,
            )
            report["experiments"]["real_pretrain_table2"] = res
            h = res["hope"]
            tr = [r for r in res["real_table2_comparison"] if r["model"] == "transformer"][0]
            return (
                f"HOPE-{args.mode} Holdout PPL {h['init_holdout_ppl']}->{h['final_holdout_ppl']} (Tr={tr['holdout_ppl']}); WikiText-2={h['final_wikitext2_ppl']} (Tr={tr['wikitext2_val_ppl']}); {h['gpu_tokens_per_sec']} tok/s",
                {"hope_holdout_ppl": h["final_holdout_ppl"], "hope_wikitext2_ppl": h["final_wikitext2_ppl"], "tr_wikitext2_ppl": tr["wikitext2_val_ppl"], "hope_tps": h["gpu_tokens_per_sec"]},
                h["best_checkpoint"],
                "completed",
            )
        _run_tracked_stage(
            "real_pretrain_table2",
            f"[1/10] Real Pre-training & Table 2 ({args.mode.upper()}: TinyStories + FineWeb-Edu -> WikiText-2)...",
            "CPU+GPU",
            _s1,
            force_run=needs_extend_steps,
        )

    # 2. Live Checkpoint Inference Verification (Training -> Action!)
    if experiment in ("all", "improved_suite", "lm_suite", "live_action"):
        def _s2():
            res = run_live_checkpoint_inference_action(preset=preset, scheduler=scheduler, corpus=shared_corpus)
            report["experiments"]["live_checkpoint_action"] = res
            g0 = res["generations"][0]
            print(f"  -> Reloaded {res['checkpoint_loaded']} (step {res['trained_step']}) | {res['generation_tokens_per_sec']} gen tok/s")
            print(f"  -> Sample Live Output: \"{g0['prompt']} {g0['generated_continuation'][:90]}...\"")
            return (
                f"Reloaded ckpt step {res['trained_step']}: WikiText-2 PPL={res['reloaded_wikitext2_sample_ppl']}, Gen={res['generation_tokens_per_sec']} tok/s",
                {"reloaded_wikitext2_ppl": res["reloaded_wikitext2_sample_ppl"], "gen_tps": res["generation_tokens_per_sec"]},
                res["checkpoint_loaded"],
                "completed",
            )
        _run_tracked_stage("live_checkpoint_action", "[2/10] Training -> Action Verification (Load Real .pt Checkpoint & Generate)...", "GPU", _s2)

    # 3. Real Figure 10: Context Usage vs Perplexity on Real WikiText-2 Articles
    if experiment in ("all", "improved_suite", "lm_suite", "real_context_ppl"):
        def _s3():
            res = run_real_context_usage_fig10(preset=preset, scheduler=scheduler, corpus=shared_corpus)
            report["experiments"]["real_context_ppl_fig10"] = res
            curves = res["real_wikitext2_ppl_by_context"]
            print(f"  -> Real WikiText-2 Context PPL: {curves}")
            return (
                f"Real WikiText-2 Context PPL HOPE={curves.get('hope', {})}",
                curves,
                None,
                "completed",
            )
        _run_tracked_stage("real_context_ppl_fig10", "[3/10] Real Figure 10 (Context Usage vs Perplexity on WikiText-2)...", "CPU+GPU", _s3)

    # 4. Real Table 6: 8-Variant HOPE Ablations on Real BPE Tokens
    if experiment in ("all", "hope_ablations"):
        def _s4():
            rows = run_real_table6_ablations(scheduler=scheduler, corpus=shared_corpus, train_steps=45)
            report["experiments"]["real_ablations_table6"] = rows
            r0 = rows[0]
            return (
                f"8 real-text variants done; Full HOPE Holdout PPL={r0['real_holdout_ppl']}, WikiText-2 PPL={r0['real_wikitext2_ppl']}",
                {"full_hope_holdout_ppl": r0["real_holdout_ppl"], "full_hope_wikitext2_ppl": r0["real_wikitext2_ppl"]},
                None,
                "completed",
            )
        _run_tracked_stage("real_ablations_table6", "[4/10] Real Table 6 (8-Variant HOPE Ablations on TinyStories+FineWeb-Edu)...", "GPU", _s4)

    # 5. Real Figure 7: allenai/qasper CMS Levels 1..4 & Lowest Frequency Sweep
    if experiment in ("all", "improved_suite", "real_qasper"):
        def _s5():
            res = run_real_qasper_cms(
                preset=preset,
                scheduler=scheduler,
                max_papers=4,
                sweep_frequencies=(experiment == "all"),
                mode=args.mode,
            )
            report["experiments"]["real_qasper_cms_fig7"] = res
            rows = res["results_by_level"]
            best = min(rows, key=lambda r: r["avg_qasper_perplexity"])
            return (
                f"{len(rows)} real QASPER {args.mode} CMS configs done; Best PPL={best['avg_qasper_perplexity']} (L={best['memory_levels']}, F={best['lowest_freq_chunk']})",
                {"num_configs": len(rows), "best_qasper_ppl": best["avg_qasper_perplexity"]},
                None,
                "completed",
            )
        _run_tracked_stage("real_qasper_cms_fig7", f"[5/10] Real Figure 7 (allenai/qasper {args.mode.upper()} CMS Levels 1..4)...", "CPU+GPU", _s5)

    # 6. Real Table 3 (rajpurkar/squad) & Figure 9 (RMT-team/babilong 0k/1k/2k)
    if experiment in ("all", "improved_suite", "real_squad_babilong"):
        def _s6():
            res = run_real_squad_and_babilong(preset=preset, scheduler=scheduler, mode=args.mode)
            report["experiments"]["real_squad_babilong"] = res
            sq_i = res["squad"]["ICL_Baseline"]
            sq_best_key = "SA_CMS_HOPE_3L" if "SA_CMS_HOPE_3L" in res["squad"] else "HOPE_CMS_3L"
            sq_h = res["squad"][sq_best_key]
            return (
                f"Real SQuAD {sq_best_key}: prob={sq_h['avg_target_token_prob']} EM={sq_h.get('exact_match_pct', 0)}% F1={sq_h.get('token_f1_pct', 0)}% vs ICL prob={sq_i['avg_target_token_prob']} EM={sq_i.get('exact_match_pct', 0)}%",
                {"squad_best": sq_h, "squad_icl": sq_i},
                None,
                "completed",
            )
        _run_tracked_stage("real_squad_babilong", f"[6/10] Real Table 3 (SQuAD) & Figure 9 (BABILong 0k/1k/2k, {args.mode.upper()})...", "CPU+GPU", _s6)

    # 7. Real Figure 6: fancyzhx/dbpedia_14 Class-Incremental Learning
    if experiment in ("all", "improved_suite", "real_dbpedia"):
        def _s7():
            res = run_real_dbpedia_continual_learning(preset=preset, scheduler=scheduler, mode=args.mode)
            report["experiments"]["real_dbpedia_cl_fig6"] = res
            m = res["methods"]
            return (
                f"Real DBpedia-14 ({args.mode}, 14 cls): ICL={m['ICL']['final_acc_pct']}%, EWC={m['EWC']['final_acc_pct']}%, InCA={m['InCA']['final_acc_pct']}%, HOPE={m['HOPE']['final_acc_pct']}%",
                {k: v["final_acc_pct"] for k, v in m.items()},
                None,
                "completed",
            )
        _run_tracked_stage("real_dbpedia_cl_fig6", f"[7/10] Real Figure 6 (fancyzhx/dbpedia_14 — 14-Class Continual Learning, {args.mode.upper()})...", "CPU+GPU", _s7)

    # 8. Expressive Optimizers: Parallel CPU (Fig. 4 & §4.3) + GPU (Fig. 11 & Real-Data Fig. 12)
    if experiment in ("all", "optimizers"):
        def _s8():
            # Launch CPU math tasks asynchronously on CPU pool WHILE GPU runs ViT & Real LM Efficiency!
            f_fig4 = scheduler.submit_cpu(run_figure4_toy_curvature)
            f_ortho = scheduler.submit_cpu(run_orthogonal_continual_tasks)
            fig11 = run_m3_vs_adamw_muon_benchmark(device=str(scheduler.gpu_device))
            fig12 = run_real_figure12_optimizer_efficiency(scheduler=scheduler, corpus=shared_corpus)
            fig4 = f_fig4.result()
            ortho = f_ortho.result()
            report["experiments"]["optimizers_cpu_gpu"] = {
                "figure4_toy_curvature_cpu": fig4,
                "section4_3_orthogonal_tasks_cpu": ortho,
                "figure11_vit_gpu": fig11,
                "figure12_real_lm_efficiency_gpu": fig12,
            }
            m3_t = fig12["measured_real_timings"]["m3"]
            mu_t = fig12["measured_real_timings"]["muon"]
            print(
                f"  -> [CPU] Fig4 Delta loss={fig4['delta_momentum']['final_loss']} | "
                f"[GPU] Fig11 M3 test_loss={fig11['m3_multiscale']['test_loss']} | "
                f"Fig12 Real LM: Muon={mu_t['ms_per_step']}ms, M3={m3_t['ms_per_step']}ms ({m3_t['tokens_per_sec']} tok/s)"
            )
            return (
                f"CPU Fig4+§4.3 done; GPU Fig11 M3={fig11['m3_multiscale']['test_loss']}; Real LM M3={m3_t['ms_per_step']}ms ({m3_t['tokens_per_sec']} tok/s)",
                {"fig11_m3_test_loss": fig11["m3_multiscale"]["test_loss"], "fig12_m3_ms": m3_t["ms_per_step"], "fig12_m3_tps": m3_t["tokens_per_sec"]},
                None,
                "completed",
            )
        _run_tracked_stage("optimizers_cpu_gpu", "[8/10] Expressive Optimizers (Parallel CPU Fig.4/§4.3 + GPU Fig.11 & Real Fig.12)...", "CPU+GPU Parallel", _s8)

    # 9. Formal Language Recognition (Table 5 — Exact Automata Benchmarks on GPU)
    if experiment in ("all", "formal_lang"):
        def _s9():
            t5 = run_table5_formal_language_recognition(device=str(scheduler.gpu_device))
            report["experiments"]["formal_languages_table5"] = t5
            hp = t5["measured_formal_languages"]["hope"]["Parity"]
            return (
                f"6 formal languages x 5 models done; HOPE Parity Bin0={hp['Bin0']}% Bin1={hp['Bin1']}%",
                {"hope_parity": hp},
                None,
                "completed",
            )
        _run_tracked_stage("formal_languages_table5", "[9/10] Section 9.5 Table 5 (6 Formal Automata Languages x Bin0/Bin1)...", "GPU", _s9)

    # 10. MAD Algorithmic Benchmark (Table 4 — 5 Tasks on GPU)
    if experiment in ("all", "mad_table4"):
        def _s10():
            t4 = run_table4_mad_synthetic(device=str(scheduler.gpu_device))
            report["experiments"]["mad_benchmark_table4"] = t4
            hope_r = [r for r in t4["measured_local"] if r["model"] == "hope"][0]
            return (
                f"5 MAD algorithmic tasks x 4 models done; HOPE Mem={hope_r['Memorization']}%",
                hope_r,
                None,
                "completed",
            )
        _run_tracked_stage("mad_benchmark_table4", "[10/10] Section 9.4 Table 4 (5 MAD Algorithmic Tasks)...", "GPU", _s10)

    os.makedirs("results", exist_ok=True)
    if experiment in ("all", "paper_report"):
        md_path = Path("results") / "paper_tables_reference.md"
        md_path.write_text(render_paper_tables_markdown(), encoding="utf-8")

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    _persist_report(out_path, report)
    stats = tracker.get_completion_stats()
    tracker.add_session_note(
        f"100% REAL CPU+GPU run (`--preset {preset_name} --experiment {experiment} --fresh={args.fresh}`) "
        f"in {report['elapsed_seconds']}s — Progress: {stats['completed']}/{stats['total']} ({stats['pct_completed']}%)."
    )
    scheduler.shutdown()

    print("\n" + "=" * 88)
    print(f"HOÀN TẤT 100% REAL PIPELINE TRONG {report['elapsed_seconds']}s! Tiến độ: {stats['completed']}/{stats['total']} ({stats['pct_completed']}%)")
    print(f"  - Kết quả thực tế  : {out_path}")
    print(f"  - Trạng thái train : {tracker.state_path}")
    print(f"  - Báo cáo bàn giao : {tracker.handoff_root_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
