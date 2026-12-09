"""
Persistent Training Progress Tracker, Checkpoint Manager & AI Handoff Report Generator.

Tracks 100% REAL training & evaluation runs with explicit CPU vs GPU compute telemetry
(`assigned_compute`, `cpu_percent`, `ram_rss_mb`, `gpu_peak_vram_mb`, `wall_seconds`),
saves state atomically to `results/training_state.json`, and continuously updates
`AI_HANDOFF_REPORT.md` so any future developer or AI session knows immediately what was
completed on real data, which checkpoints exist, and what to do next.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import os
import platform


STATE_VERSION = "2.0-real-cpu-gpu"

# Ordered 10-stage 100% REAL pipeline (ZERO synthetic/mock text or fake transition tables!)
CANONICAL_STAGES: List[Dict[str, str]] = [
    {
        "id": "real_pretrain_table2",
        "name": "Real Pre-training (HOPE + Transformer++/Titans/DeltaNet/Linear) on TinyStories + FineWeb-Edu -> WikiText-2",
        "paper_ref": "Section 8.3 & Section 9.3 Table 2 (HF: TinyStories, FineWeb-Edu, WikiText-2)",
        "compute": "CPU (Stream/BPE/Pin) + GPU (Train/Eval)",
        "cli_flag": "real_pretrain",
    },
    {
        "id": "live_checkpoint_action",
        "name": "End-to-End Training -> Action Verification (Reload hope_lm_real_best.pt & Live Generation)",
        "paper_ref": "Real Checkpoint Inference & WikiText-2 Verification",
        "compute": "GPU (RTX 3050 Inference)",
        "cli_flag": "live_action",
    },
    {
        "id": "real_context_ppl_fig10",
        "name": "Real Context Usage vs Perplexity (32..256 tokens) on WikiText-2 Articles",
        "paper_ref": "Section 9.6, Figure 10 (HF: Salesforce/wikitext)",
        "compute": "CPU (Prep) + GPU (Eval)",
        "cli_flag": "real_context_ppl",
    },
    {
        "id": "real_ablations_table6",
        "name": "Real 8-Variant HOPE Ablation Study on TinyStories + FineWeb-Edu -> WikiText-2",
        "paper_ref": "Section 9.6, Table 6 (100% Real BPE Tokens)",
        "compute": "GPU (RTX 3050 Training)",
        "cli_flag": "hope_ablations",
    },
    {
        "id": "real_qasper_cms_fig7",
        "name": "Real QASPER Full-Paper Perplexity across CMS Levels 1..4 & Lowest Frequencies",
        "paper_ref": "Section 7.3 & Section 9.1 Fig. 7 Right (HF: allenai/qasper)",
        "compute": "CPU (Parquet Stream) + GPU (SmolLM2-135M + CMS)",
        "cli_flag": "real_qasper",
    },
    {
        "id": "real_squad_babilong",
        "name": "Real SQuAD Short In-Context Recall & BABILong (0k/1k/2k) QA Evaluation",
        "paper_ref": "Section 9.4 Table 3 & Section 9.2 Fig. 9 (HF: rajpurkar/squad, RMT-team/babilong)",
        "compute": "CPU (Async Stream) + GPU (SmolLM2-135M + CMS)",
        "cli_flag": "real_squad_babilong",
    },
    {
        "id": "real_dbpedia_cl_fig6",
        "name": "Real DBpedia-14 Class-Incremental Learning (14 Classes / 7 Sequential Tasks)",
        "paper_ref": "Section 9.1, Figure 6 (HF: fancyzhx/dbpedia_14)",
        "compute": "CPU (Stream) + GPU (SmolLM2 Embed & CMS)",
        "cli_flag": "real_dbpedia",
    },
    {
        "id": "optimizers_cpu_gpu",
        "name": "Expressive Optimizers: Fig. 4 & §4.3 (CPU) + Fig. 11 & Real-Data Fig. 12 Efficiency (GPU)",
        "paper_ref": "Sections 4.2–4.5, 7.2 & 9.7 (Eq. 42–57, Alg. 1)",
        "compute": "CPU (Fig.4/§4.3) + GPU (Fig.11/Fig.12)",
        "cli_flag": "optimizers",
    },
    {
        "id": "formal_languages_table5",
        "name": "Formal Language Recognition (6 Automata Languages x Bin0/Bin1 x 5 Models)",
        "paper_ref": "Section 9.5, Table 5 (Irie et al. 2023)",
        "compute": "GPU (RTX 3050 Training)",
        "cli_flag": "formal_lang",
    },
    {
        "id": "mad_benchmark_table4",
        "name": "MAD Algorithmic Benchmark (5 Tasks: Compression, ICR, Fuzzy ICR, Selective Copying, Memorization)",
        "paper_ref": "Section 9.4, Table 4 (Poli et al. 2024)",
        "compute": "GPU (RTX 3050 Training)",
        "cli_flag": "mad_table4",
    },
]

COMPLETED_WORK_LOG_DEFAULT: List[Dict[str, str]] = [
    {
        "area": "Core Expressive Optimizers",
        "details": "DeltaGD (Eq. 56–57, App. C), Preconditioned & Delta Momentum (Eq. 46–49), FeatureMapMomentum (Eq. 51), DMGD + Newton-Schulz (Eq. 50 & 52), Muon (Eq. 42), AdaMuon (Fig. 12), and M3 (Alg. 1, Eq. 75).",
        "files": "nested_learning/optimizers/{dgd.py, momentum_variants.py, m3.py}",
    },
    {
        "area": "Continuum Memory System (CMS)",
        "details": "Sequential (Eq. 70/73), Exact Chunk-Accumulated Eq. 71, Nested (Eq. 72), Independent (Eq. 74), and Section 7.3 Pre-trained SwiGLU Ad-hoc Level Stacking (bit-exact at eta=0).",
        "files": "nested_learning/cms/{blocks.py, continuum_memory.py}, nested_learning/hope/pretrained.py",
    },
    {
        "area": "Deep Self-Referential Titans, HOPE & Baselines",
        "details": "6 self-modifying 2-layer MLP memories, Conv1d(k=4), L2 q/k norm, dual-chunk accumulation (Eq. 90), linear memory forms (Eq. 92–93), HOPE/Hope-Attention, and baselines (Transformer++, Linear/RetNet, DeltaNet, Titans, LSTM, DuoAttention, EWC, InCA).",
        "files": "nested_learning/titans/self_referential_titans.py, nested_learning/hope/{blocks.py, model.py, baselines.py}",
    },
    {
        "area": "Heterogeneous CPU/GPU Scheduler & 7 Official HuggingFace Datasets",
        "details": "Zero-mock real pipeline partitioning CPU (concurrent HF streaming, BPE tokenization, pinned-memory DMA, Fig. 4/§4.3) and GPU (RTX 3050 Ampere TF32 training/eval/inference) across TinyStories, FineWeb-Edu, WikiText-2, QASPER, BABILong, SQuAD, DBpedia-14.",
        "files": "nested_learning/compute_scheduler.py, nested_learning/datasets_loader.py, nested_learning/experiments/exp_real_datasets.py",
    },
    {
        "area": "Document Q&A Chatbot Website (Gemini/ChatGPT Style)",
        "details": "FastAPI SSE streaming webapp with Light/Dark Mode, document upload/toggle/delete/clear-all/restore, bilingual BM25 RAG + SmolLM2-135M HOPE-CMS online adaptation.",
        "files": "run_chatbot.py, webapp/{server.py, rag_engine.py, static/*}",
    },
]


def _local_now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class TrainingProgressTracker:
    """Manages persistent real training progress, CPU/GPU telemetry, checkpoints, and AI_HANDOFF_REPORT.md."""

    def __init__(self, preset: str = "small_gpu", workspace_root: Optional[str] = None, fresh: bool = False):
        self.preset = preset
        self.root = Path(workspace_root) if workspace_root else Path.cwd()
        self.results_dir = self.root / "results"
        self.ckpt_dir = self.root / "checkpoints" / preset
        self.state_path = self.results_dir / f"training_state_{preset}.json"
        self.latest_state_path = self.results_dir / "training_state.json"
        self.handoff_root_path = self.root / "AI_HANDOFF_REPORT.md"
        self.handoff_results_path = self.results_dir / "AI_HANDOFF_REPORT.md"

        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        if fresh:
            self.state = self._make_fresh_state()
            self.save()
        else:
            self.state = self._load_or_init()

    def _make_fresh_state(self) -> Dict[str, Any]:
        stages = {spec["id"]: self._blank_stage(spec) for spec in CANONICAL_STAGES}
        return {
            "state_version": STATE_VERSION,
            "paper": "Nested Learning: The Illusion of Deep Learning Architecture (arXiv:2512.24695v1)",
            "preset": self.preset,
            "data_policy": "100% REAL HuggingFace Datasets & Exact Paper Algorithmic Benchmarks (ZERO mock/synthetic text)",
            "created_at": _local_now(),
            "updated_at": _local_now(),
            "environment": {},
            "compute_split": {},
            "pytest_status": {"status": "not_run", "summary": "", "updated_at": None},
            "stages": stages,
            "checkpoints": {},
            "completed_work_log": list(COMPLETED_WORK_LOG_DEFAULT),
            "session_history": [],
        }

    def _load_or_init(self) -> Dict[str, Any]:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if data.get("state_version") == STATE_VERSION:
                    stages = data.setdefault("stages", {})
                    for spec in CANONICAL_STAGES:
                        if spec["id"] not in stages:
                            stages[spec["id"]] = self._blank_stage(spec)
                    data.setdefault("checkpoints", {})
                    data.setdefault("completed_work_log", list(COMPLETED_WORK_LOG_DEFAULT))
                    data.setdefault("session_history", [])
                    return data
            except Exception:
                pass
        return self._make_fresh_state()

    @staticmethod
    def _blank_stage(spec: Dict[str, str]) -> Dict[str, Any]:
        return {
            "id": spec["id"],
            "name": spec["name"],
            "paper_ref": spec["paper_ref"],
            "compute": spec["compute"],
            "cli_flag": spec["cli_flag"],
            "status": "pending",
            "started_at": None,
            "finished_at": None,
            "elapsed_seconds": None,
            "telemetry": {},
            "summary": "",
            "metrics": {},
            "checkpoint_path": None,
            "error": None,
        }

    def set_environment(
        self,
        hw: Dict[str, Any],
        torch_version: str = "",
        cuda_version: str = "",
        compute_split: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.state["environment"] = {
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "torch": torch_version,
            "cuda": cuda_version,
            "device_name": hw.get("device_name", "unknown"),
            "vram_gb": hw.get("vram_gb", 0.0),
            "cuda_available": hw.get("cuda_available", False),
            "recommended_preset": hw.get("recommended_preset", "small_gpu"),
        }
        if compute_split is not None:
            self.state["compute_split"] = compute_split
        self.save()

    def record_pytest(self, passed: bool, summary: str) -> None:
        self.state["pytest_status"] = {
            "status": "passed" if passed else "failed",
            "summary": summary,
            "updated_at": _local_now(),
        }
        self.save()

    def is_stage_completed(self, stage_id: str) -> bool:
        return self.state["stages"].get(stage_id, {}).get("status") == "completed"

    def start_stage(self, stage_id: str) -> None:
        st = self.state["stages"][stage_id]
        st["status"] = "in_progress"
        st["started_at"] = _local_now()
        st["error"] = None
        self.save()

    def complete_stage(
        self,
        stage_id: str,
        elapsed_seconds: float,
        summary: str,
        metrics: Optional[Dict[str, Any]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
        checkpoint_path: Optional[str] = None,
        status: str = "completed",
    ) -> None:
        st = self.state["stages"][stage_id]
        st["status"] = status
        st["finished_at"] = _local_now()
        st["elapsed_seconds"] = round(float(elapsed_seconds), 2)
        st["summary"] = summary
        if metrics is not None:
            st["metrics"] = metrics
        if telemetry is not None:
            st["telemetry"] = telemetry
        if checkpoint_path is not None:
            st["checkpoint_path"] = checkpoint_path
        st["error"] = None
        self.save()

    def fail_stage(self, stage_id: str, error_msg: str, elapsed_seconds: float = 0.0) -> None:
        st = self.state["stages"][stage_id]
        st["status"] = "failed"
        st["finished_at"] = _local_now()
        st["elapsed_seconds"] = round(float(elapsed_seconds), 2)
        st["error"] = error_msg
        self.save()

    def register_checkpoint(
        self,
        name: str,
        path: str,
        step: int,
        total_steps: int,
        metrics: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        p = Path(path)
        size_mb = round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0
        self.state["checkpoints"][name] = {
            "path": str(path).replace("\\", "/"),
            "step": step,
            "total_steps": total_steps,
            "is_finished": step >= total_steps,
            "size_mb": size_mb,
            "metrics": metrics,
            "config": config or {},
            "saved_at": _local_now(),
        }
        self.save()

    def add_session_note(self, note: str) -> None:
        self.state["session_history"].append({"timestamp": _local_now(), "note": note})
        self.state["session_history"] = self.state["session_history"][-30:]
        self.save()

    def get_pending_stage_ids(self) -> List[str]:
        return [spec["id"] for spec in CANONICAL_STAGES if self.state["stages"][spec["id"]]["status"] != "completed"]

    def get_completion_stats(self) -> Dict[str, Any]:
        total = len(CANONICAL_STAGES)
        counts = {"completed": 0, "in_progress": 0, "pending": 0, "failed": 0, "skipped": 0}
        for spec in CANONICAL_STAGES:
            s = self.state["stages"][spec["id"]]["status"]
            counts[s] = counts.get(s, 0) + 1
        return {"total": total, "pct_completed": round(100.0 * counts["completed"] / max(1, total), 1), **counts}

    def save(self) -> None:
        self.state["updated_at"] = _local_now()
        payload = json.dumps(self.state, indent=2, ensure_ascii=False)
        for target in (self.state_path, self.latest_state_path):
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, target)

        md_text = self.render_ai_handoff_markdown()
        self.handoff_root_path.write_text(md_text, encoding="utf-8")
        self.handoff_results_path.write_text(md_text, encoding="utf-8")

    def render_ai_handoff_markdown(self) -> str:
        stats = self.get_completion_stats()
        env = self.state.get("environment", {})
        cs = self.state.get("compute_split", {})
        pytest_info = self.state.get("pytest_status", {})
        pending_ids = self.get_pending_stage_ids()

        lines: List[str] = []
        lines.append("# AI & Developer Handoff Report — Nested Learning (`arXiv:2512.24695v1`)")
        lines.append("")
        lines.append("> **Chính sách dữ liệu:** 100% số liệu thực chạy trực tiếp trên 7 bộ dataset HuggingFace chính thức (`TinyStories`, `FineWeb-Edu`, `WikiText-2`, `QASPER`, `BABILong`, `SQuAD`, `DBpedia-14`) & các chuẩn toán học của bài báo — **KHÔNG ảo hóa / KHÔNG dùng văn bản giả lập**.")
        lines.append("> Báo cáo tự động cập nhật sau mỗi giai đoạn cho người sau hoặc phiên AI tiếp theo.")
        lines.append("")
        lines.append(f"- **Cập nhật lần cuối:** `{self.state.get('updated_at', '')}`")
        lines.append(f"- **Preset hiện tại:** `{self.preset}`")
        lines.append(
            f"- **Tiến độ tổng thể ({self.preset}):** **{stats['completed']}/{stats['total']} giai đoạn hoàn tất ({stats['pct_completed']}%)** "
            f"(Đang chạy: {stats['in_progress']} | Chờ: {stats['pending']} | Lỗi: {stats['failed']})"
        )
        lines.append(
            f"- **Phân chia phần cứng thực tế:** CPU `{cs.get('cpu_physical_cores', '?')} nhân / {cs.get('cpu_logical_threads', '?')} luồng` "
            f"(`{cs.get('ram_total_gb', '?')} GB RAM`) + GPU `{env.get('device_name', 'N/A')}` (`{env.get('vram_total_gb', env.get('vram_gb', 0))} GB VRAM`, PyTorch `{env.get('torch', 'N/A')}`)"
        )
        lines.append(
            f"- **Trạng thái kiểm thử (`pytest`):** `{pytest_info.get('status', 'not_run')}` — {pytest_info.get('summary', 'Chưa ghi nhận')}"
        )
        lines.append("")

        # Compute Split Policy Table
        wp = cs.get("workload_policy", {})
        if wp:
            lines.append("## 1. Phân Chia Công Việc Thực Tế Giữa CPU và GPU")
            lines.append("")
            lines.append("| Bộ xử lý | Nhiệm vụ đảm nhận |")
            lines.append("| :--- | :--- |")
            lines.append("| **CPU (Đa luồng + Pinned RAM)** | " + " • ".join(wp.get("cpu_tasks", [])) + " |")
            lines.append("| **GPU (CUDA + TF32)** | " + " • ".join(wp.get("gpu_tasks", [])) + " |")
            lines.append("")

        # Live Stages Table
        lines.append("## 2. Trạng Thái 10 Giai Đoạn Huấn Luyện & Thực Nghiệm Thực Tế")
        lines.append("")
        lines.append("| # | Stage ID | Phân bổ CPU/GPU | Trạng thái | Thời gian | Peak VRAM / RAM | Kết quả đo thực tế |")
        lines.append("| :-: | :--- | :--- | :---: | :---: | :---: | :--- |")
        badge_map = {
            "completed": "✅ DONE",
            "in_progress": "🔄 RUNNING",
            "pending": "⏳ PENDING",
            "failed": "❌ FAILED",
            "skipped": "⏭️ SKIPPED",
        }
        for idx, spec in enumerate(CANONICAL_STAGES, 1):
            st = self.state["stages"][spec["id"]]
            badge = badge_map.get(st["status"], st["status"])
            dur = f"{st['elapsed_seconds']}s" if st["elapsed_seconds"] is not None else "—"
            tel = st.get("telemetry") or {}
            mem_str = f"{tel.get('gpu_peak_vram_mb', 0)} MB / {tel.get('ram_rss_mb', 0)} MB" if tel else "—"
            detail = st["error"] if st["status"] == "failed" and st["error"] else (st["summary"] or "—")
            lines.append(f"| {idx} | `{spec['id']}` | {spec['compute']} | {badge} | {dur} | {mem_str} | {detail} |")
        lines.append("")

        # Checkpoints Table
        lines.append("## 3. Model Checkpoints Thực Tế Đã Lưu (Training → Action)")
        lines.append("")
        ckpts = self.state.get("checkpoints", {})
        if not ckpts:
            lines.append("_Chưa có checkpoint `.pt` nào._")
        else:
            lines.append("| Tên Checkpoint | Đường dẫn | Step | Dung lượng | Trạng thái | Chỉ số thực đo | Lưu lúc |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :--- | :---: |")
            for name, info in ckpts.items():
                done_flag = "✅ Ready" if info.get("is_finished") else "🔄 Resume"
                m_str = ", ".join(f"{k}={v}" for k, v in (info.get("metrics") or {}).items())
                lines.append(
                    f"| `{name}` | `{info['path']}` | {info['step']}/{info['total_steps']} | "
                    f"{info['size_mb']} MB | {done_flag} | {m_str or '—'} | {info.get('saved_at', '')} |"
                )
        lines.append("")

        # Completed Work
        lines.append("## 4. Các Hạng Mục Mã Nguồn Đã Hoàn Thiện (Do Not Redo)")
        lines.append("")
        for item in self.state.get("completed_work_log", []):
            lines.append(f"- **{item['area']}:** {item['details']} (`{item['files']}`)")
        lines.append("")

        # Next Actions
        lines.append("## 5. Hướng Dẫn Tiếp Tục Cho Người Sau / Phiên AI Tiếp Theo")
        lines.append("")
        if pending_ids:
            lines.append("Các giai đoạn chưa xong: " + ", ".join(f"`{p}`" for p in pending_ids))
            lines.append("```powershell")
            lines.append("# 1. Quét CPU/GPU/RAM máy hiện tại để xem phương án train phù hợp:")
            lines.append("python run_paper.py --experiment scan")
            lines.append("# 2. Tự động quét & chạy tiếp các giai đoạn còn lại:")
            lines.append(f"python run_paper.py --experiment all --resume")
            lines.append("```")
        else:
            lines.append(f"Toàn bộ **{stats['total']}/{stats['total']} giai đoạn thực tế trên preset `{self.preset}` ĐÃ HOÀN TẤT (0 dữ liệu giả lập)**.")
            lines.append("")
            lines.append("- **Khi chuyển sang máy khác — Quét CPU/GPU trước khi train:** `python run_paper.py --experiment scan` (lưu tại `results/hardware_plan.json`)")
            lines.append("- **Tự động quét máy & huấn luyện tiếp từ checkpoint thật (`hope_lm_real_latest.pt`):** `python run_paper.py --experiment real_pretrain --resume` (tự động điều chỉnh `batch_size`, `seq_len`, `train_steps`, `cpu_workers`, `precision` theo GPU/CPU máy mới)")
            lines.append("- **Bật website Chatbot hỏi đáp tài liệu:** `python run_chatbot.py` (truy cập `http://127.0.0.1:8000`)")
            lines.append("- **Chạy lại toàn bộ từ đầu đè kết quả cũ:** `python run_paper.py --experiment all --fresh`")
        lines.append("")

        history = self.state.get("session_history", [])
        if history:
            lines.append("## 6. Nhật Ký Phiên Huấn Luyện")
            lines.append("")
            for entry in history[-15:]:
                lines.append(f"- `{entry['timestamp']}` — {entry['note']}")
            lines.append("")

        return "\n".join(lines)
