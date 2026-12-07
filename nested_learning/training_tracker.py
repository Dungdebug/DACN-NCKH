"""
Persistent Training Progress Tracker, Checkpoint Manager & AI Handoff Report Generator.

Designed specifically so that:
1. Every training step/stage and paper experiment saves its state atomically to
   `results/training_state.json` and PyTorch checkpoints to `checkpoints/<preset>/`.
2. Any interrupted run can be resumed seamlessly (`--resume`) without repeating completed work.
3. After EVERY completed stage (or failure/interruption), an up-to-date, machine- and human-readable
   handoff report is written to `AI_HANDOFF_REPORT.md` (and `results/AI_HANDOFF_REPORT.md`) so the
   next developer or AI session knows immediately:
   - What has already been built and verified
   - Which training runs & experiments are completed / in-progress / pending / failed
   - Exact saved checkpoints, metrics, and comparison to arXiv:2512.24695v1
   - Exact next actions and CLI commands to continue completing the product.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import os
import platform


STATE_VERSION = "1.0"

# Ordered canonical pipeline stages for full Nested Learning (arXiv:2512.24695v1) reproduction
CANONICAL_STAGES: List[Dict[str, str]] = [
    {
        "id": "train_hope",
        "name": "HOPE Language Model Training (Checkpointed)",
        "paper_ref": "Section 8.3 (Eq. 94–97) & Section 9.3",
        "cli_flag": "train_hope",
    },
    {
        "id": "optimizers",
        "name": "Expressive Optimizers (§4.3, Fig. 4, Fig. 11 ViT, Fig. 12 Efficiency)",
        "paper_ref": "Sections 4.2–4.5, 7.2 & 9.7",
        "cli_flag": "optimizers",
    },
    {
        "id": "continual_cl",
        "name": "Class-Incremental Learning (CLINC / Banking / DBpedia — ICL, EWC, InCA, HOPE)",
        "paper_ref": "Section 9.1, Figure 6",
        "cli_flag": "continual_cl",
    },
    {
        "id": "cms_levels",
        "name": "CMS Memory Levels (1..4) & Lowest Frequency Sweep (MK-NIAH, LongHealth, QASPER)",
        "paper_ref": "Section 7.3 & Section 9.1, Figure 7",
        "cli_flag": "cms_levels",
    },
    {
        "id": "ctnl",
        "name": "Continual Translation of a Novel Language (Kalamang & Manchu ChrF)",
        "paper_ref": "Section 9.1, Figure 8",
        "cli_flag": "ctnl",
    },
    {
        "id": "niah_table1",
        "name": "Complete 6-Task RULER Needle-In-A-Haystack Suite",
        "paper_ref": "Section 9.2, Table 1",
        "cli_flag": "niah_table1",
    },
    {
        "id": "babilong_ctx",
        "name": "BABILong Multi-Hop Reasoning & Context Usage vs Perplexity",
        "paper_ref": "Section 9.2 Fig. 9 & Section 9.6 Fig. 10",
        "cli_flag": "babilong_ctx",
    },
    {
        "id": "lm_benchmarks",
        "name": "LM & Common-Sense Reasoning, Short In-Context Recall & MAD Synthetic (5 tasks)",
        "paper_ref": "Section 9.3 Table 2, Section 9.4 Tables 3–4",
        "cli_flag": "lm_benchmarks",
    },
    {
        "id": "formal_lang",
        "name": "Formal Language Recognition (6 Languages x Bin0/Bin1)",
        "paper_ref": "Section 9.5, Table 5",
        "cli_flag": "formal_lang",
    },
    {
        "id": "hope_ablations",
        "name": "HOPE 8-Variant Ablation Study",
        "paper_ref": "Section 9.6, Table 6",
        "cli_flag": "hope_ablations",
    },
]

COMPLETED_WORK_LOG_DEFAULT: List[Dict[str, str]] = [
    {
        "area": "Core Expressive Optimizers",
        "details": "Implemented DeltaGD (Eq. 56–57, App. C), Preconditioned & Delta Momentum (Eq. 46–49), FeatureMapMomentum (Eq. 51), DMGD + Newton-Schulz (Eq. 50 & 52), Muon (Eq. 42), AdaMuon (Fig. 12), and M3 (Alg. 1, Eq. 75).",
        "files": "nested_learning/optimizers/{dgd.py, momentum_variants.py, m3.py}",
    },
    {
        "area": "Continuum Memory System (CMS)",
        "details": "Implemented Sequential (Eq. 70/73), Exact Chunk-Accumulated Eq. 71, Nested (Eq. 72), Independent (Eq. 74), and Section 7.3 Pre-trained SwiGLU Ad-hoc Level Stacking (bit-exact at eta=0).",
        "files": "nested_learning/cms/{blocks.py, continuum_memory.py}, nested_learning/hope/pretrained.py",
    },
    {
        "area": "Deep Self-Referential Titans & HOPE + Baselines",
        "details": "Implemented 6 self-modifying 2-layer MLP memories, Conv1d(k=4), L2 q/k norm, dual-chunk accumulation fix (Eq. 90), linear memory forms (Eq. 92–93), HOPE/Hope-Attention, and baselines (Transformer++, Linear/RetNet, DeltaNet, Titans, LSTM, DuoAttention, EWC, InCA).",
        "files": "nested_learning/titans/self_referential_titans.py, nested_learning/hope/{blocks.py, model.py, baselines.py}",
    },
    {
        "area": "Paper Experiments & Verbatim Numerical Registry",
        "details": "Implemented all Section 4 & Section 9.1–9.7 experiments plus 100% verbatim Table 1–6 & Figure 4–12 registry and complete Markdown report.",
        "files": "nested_learning/paper_reference_data.py, nested_learning/experiments/*.py, docs/PAPER_COMPLETE_REPORT.md",
    },
    {
        "area": "Training Persistence & AI Handoff System",
        "details": "Added atomic `results/training_state.json`, PyTorch checkpoint save/resume (`checkpoints/<preset>/`), `--resume` CLI mode, and auto-updating `AI_HANDOFF_REPORT.md`.",
        "files": "nested_learning/training_tracker.py, run_paper.py",
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _local_now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class TrainingProgressTracker:
    """
    Manages persistent training progress, checkpoint registry, work history, and auto-generated
    `AI_HANDOFF_REPORT.md` for seamless multi-day / multi-agent continuation.
    """

    def __init__(
        self,
        preset: str = "small_gpu",
        workspace_root: Optional[str] = None,
    ):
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
        self.state: Dict[str, Any] = self._load_or_init()

    def _load_or_init(self) -> Dict[str, Any]:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                # Ensure all canonical stages exist in case new stages were added
                stages = data.setdefault("stages", {})
                for spec in CANONICAL_STAGES:
                    if spec["id"] not in stages:
                        stages[spec["id"]] = self._blank_stage(spec)
                data.setdefault("checkpoints", {})
                data.setdefault("completed_work_log", list(COMPLETED_WORK_LOG_DEFAULT))
                data.setdefault("session_history", [])
                data.setdefault("custom_next_steps", [])
                return data
            except Exception:
                pass

        stages = {spec["id"]: self._blank_stage(spec) for spec in CANONICAL_STAGES}
        return {
            "state_version": STATE_VERSION,
            "paper": "Nested Learning: The Illusion of Deep Learning Architecture (arXiv:2512.24695v1)",
            "preset": self.preset,
            "created_at": _local_now(),
            "updated_at": _local_now(),
            "environment": {},
            "pytest_status": {"status": "not_run", "summary": "", "updated_at": None},
            "stages": stages,
            "checkpoints": {},
            "completed_work_log": list(COMPLETED_WORK_LOG_DEFAULT),
            "session_history": [],
            "custom_next_steps": [],
        }

    @staticmethod
    def _blank_stage(spec: Dict[str, str]) -> Dict[str, Any]:
        return {
            "id": spec["id"],
            "name": spec["name"],
            "paper_ref": spec["paper_ref"],
            "cli_flag": spec["cli_flag"],
            "status": "pending",  # pending | in_progress | completed | failed | skipped
            "started_at": None,
            "finished_at": None,
            "elapsed_seconds": None,
            "summary": "",
            "metrics": {},
            "checkpoint_path": None,
            "error": None,
        }

    def set_environment(self, hw: Dict[str, Any], torch_version: str = "", cuda_version: str = "") -> None:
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
        self.save()

    def record_pytest(self, passed: bool, summary: str) -> None:
        self.state["pytest_status"] = {
            "status": "passed" if passed else "failed",
            "summary": summary,
            "updated_at": _local_now(),
        }
        self.save()

    def is_stage_completed(self, stage_id: str) -> bool:
        st = self.state["stages"].get(stage_id, {})
        return st.get("status") == "completed"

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
        self.state["session_history"].append({
            "timestamp": _local_now(),
            "note": note,
        })
        # Keep recent 30 entries
        self.state["session_history"] = self.state["session_history"][-30:]
        self.save()

    def get_pending_stage_ids(self) -> List[str]:
        return [
            spec["id"]
            for spec in CANONICAL_STAGES
            if self.state["stages"][spec["id"]]["status"] not in ("completed",)
        ]

    def get_completion_stats(self) -> Dict[str, Any]:
        total = len(CANONICAL_STAGES)
        counts = {"completed": 0, "in_progress": 0, "pending": 0, "failed": 0, "skipped": 0}
        for spec in CANONICAL_STAGES:
            s = self.state["stages"][spec["id"]]["status"]
            counts[s] = counts.get(s, 0) + 1
        pct = round(100.0 * counts["completed"] / max(1, total), 1)
        return {"total": total, "pct_completed": pct, **counts}

    def save(self) -> None:
        """Atomically persists JSON state and regenerates `AI_HANDOFF_REPORT.md`."""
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
        """Generates a structured, immediately actionable handoff report for future humans & AI agents."""
        stats = self.get_completion_stats()
        env = self.state.get("environment", {})
        pytest_info = self.state.get("pytest_status", {})
        pending_ids = self.get_pending_stage_ids()

        lines: List[str] = []
        lines.append("# AI & Developer Handoff Report — Nested Learning (`arXiv:2512.24695v1`)")
        lines.append("")
        lines.append("> **Tài liệu tự động cập nhật sau mỗi bước huấn luyện & thực nghiệm.**")
        lines.append("> Nếu bạn là **AI agent hoặc lập trình viên tiếp quản dự án vào phiên làm việc sau**, hãy đọc file này trước tiên cùng với `results/training_state.json` để biết chính xác những gì đã làm xong, checkpoint nào đang có trên đĩa và bước tiếp theo cần làm gì.")
        lines.append("")
        lines.append(f"- **Cập nhật lần cuối:** `{self.state.get('updated_at', '')}`")
        lines.append(f"- **Preset hiện tại:** `{self.preset}`")
        lines.append(
            f"- **Tiến độ tổng thể ({self.preset}):** **{stats['completed']}/{stats['total']} giai đoạn hoàn tất ({stats['pct_completed']}%)** "
            f"(Đang chạy: {stats['in_progress']} | Chờ: {stats['pending']} | Lỗi: {stats['failed']} | Bỏ qua: {stats['skipped']})"
        )
        lines.append(
            f"- **Môi trường phần cứng:** `{env.get('device_name', 'N/A')}` (VRAM: `{env.get('vram_gb', 0)} GB`, "
            f"CUDA: `{env.get('cuda_available', False)}`, PyTorch: `{env.get('torch', 'N/A')}`, Python: `{env.get('python', 'N/A')}`)"
        )
        lines.append(
            f"- **Trạng thái kiểm thử (`pytest`):** `{pytest_info.get('status', 'not_run')}` — {pytest_info.get('summary', 'Chưa ghi nhận')}"
        )
        lines.append("")

        # Section 1: Live Training & Experiment Status Table
        lines.append("## 1. Trạng Thái Huấn Luyện & Thực Nghiệm Theo Từng Mục Bài Báo")
        lines.append("")
        lines.append("| # | Stage ID | Nội dung & Mục bài báo | Trạng thái | Thời gian | Tóm tắt kết quả / Lỗi |")
        lines.append("| :-: | :--- | :--- | :---: | :---: | :--- |")
        status_badge = {
            "completed": "✅ DONE",
            "in_progress": "🔄 RUNNING",
            "pending": "⏳ PENDING",
            "failed": "❌ FAILED",
            "skipped": "⏭️ SKIPPED",
        }
        for idx, spec in enumerate(CANONICAL_STAGES, 1):
            st = self.state["stages"][spec["id"]]
            badge = status_badge.get(st["status"], st["status"])
            dur = f"{st['elapsed_seconds']}s" if st["elapsed_seconds"] is not None else "—"
            detail = st["error"] if st["status"] == "failed" and st["error"] else (st["summary"] or "—")
            lines.append(f"| {idx} | `{spec['id']}` | {spec['name']} (*{spec['paper_ref']}*) | {badge} | {dur} | {detail} |")
        lines.append("")

        # Section 2: Saved Checkpoints on Disk
        lines.append("## 2. Danh Sách Model Checkpoints Đã Lưu (Hỗ Trợ Resume)")
        lines.append("")
        ckpts = self.state.get("checkpoints", {})
        if not ckpts:
            lines.append("_Chưa có checkpoint `.pt` nào được lưu cho preset này._")
        else:
            lines.append("| Tên Checkpoint | Đường dẫn | Bước (Step) | Dung lượng | Hoàn tất? | Chỉ số (Metrics) | Lưu lúc |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :--- | :---: |")
            for name, info in ckpts.items():
                done_flag = "✅" if info.get("is_finished") else "🔄 Resume-ready"
                m_str = ", ".join(f"{k}={v}" for k, v in (info.get("metrics") or {}).items())
                lines.append(
                    f"| `{name}` | `{info['path']}` | {info['step']}/{info['total_steps']} | "
                    f"{info['size_mb']} MB | {done_flag} | {m_str or '—'} | {info.get('saved_at', '')} |"
                )
        lines.append("")

        # Section 3: What Has Already Been Implemented
        lines.append("## 3. Các Công Việc Đã Hoàn Thành Trước Đó (Do Not Redo)")
        lines.append("")
        for item in self.state.get("completed_work_log", []):
            lines.append(f"- **{item['area']}:** {item['details']} (`{item['files']}`)")
        lines.append("")

        # Section 4: Actionable Next Steps for the Next AI / Developer
        lines.append("## 4. Hướng Dẫn Bước Tiếp Theo Cho Người Sau / Phiên AI Tiếp Theo (NEXT ACTIONS)")
        lines.append("")
        if pending_ids:
            lines.append("### A. Các giai đoạn chưa hoàn tất trên preset hiện tại (`" + self.preset + "`):")
            lines.append("")
            for pid in pending_ids:
                st = self.state["stages"][pid]
                lines.append(f"- [ ] **`{pid}`** (*{st['paper_ref']}*) — trạng thái hiện tại: `{st['status']}`")
            lines.append("")
            lines.append("Chạy lệnh sau để **tiếp tục tự động từ đúng chỗ đang dở** (bỏ qua các mục đã DONE):")
            lines.append("```powershell")
            lines.append(f"python run_paper.py --preset {self.preset} --experiment all --resume")
            lines.append("```")
            lines.append("")
        else:
            lines.append(f"### A. Toàn bộ 10/10 giai đoạn huấn luyện & thực nghiệm trên preset `{self.preset}` ĐÃ HOÀN TẤT!")
            lines.append("")

        lines.append("### B. Các bước nâng cấp tiếp theo để hoàn thiện sản phẩm quy mô lớn / báo cáo cuối kỳ:")
        lines.append("")
        lines.append("1. **Mở rộng quy mô dữ liệu thật & `paper_exact` (khi có GPU >= 16–24GB VRAM, ví dụ Colab A100 / RunPod / Server):**")
        lines.append("   - Chạy `python run_paper.py --preset paper_exact --experiment cms_levels` với `meta-llama/Llama-3.2-3B` hoặc `Llama-3.1-8B` (Lowest Freq `512, 2048, 8192`, ngữ cảnh `4K–16K`).")
        lines.append("   - Tích hợp bộ dữ liệu thật qua HuggingFace `datasets` (`FineWeb-Edu`, `WikiText-2/103`, `QASPER`, `LongHealth`, `CLINC150`, `Banking77`, `DBpedia`, `RULER`) vào các pipeline trong `nested_learning/experiments/` để huấn luyện dài hơn trên HOPE 760M/1.3B.")
        lines.append("2. **Huấn luyện dài hơn từ checkpoint đã lưu:**")
        lines.append(f"   - Dùng lệnh `python run_paper.py --preset {self.preset} --experiment train_hope --resume --train-steps 500` để tiếp tục huấn luyện HOPE LM từ checkpoint mới nhất trong `checkpoints/{self.preset}/`.")
        lines.append("3. **Trực quan hóa biểu đồ báo cáo (Charts / Plots):**")
        lines.append(f"   - Đọc dữ liệu JSON đã lưu tại `results/paper_reproduction_{self.preset}.json` và `results/paper_reference_complete.json` để vẽ các biểu đồ tương đương Figure 4, 6, 7, 8, 9, 10, 11, 12 chèn vào báo cáo Word/LaTeX.")
        lines.append("4. **Kiểm tra trạng thái bất cứ lúc nào:**")
        lines.append("   - Chạy `python run_paper.py --preset small_gpu --experiment status` để xem nhanh tiến độ hiện tại.")
        lines.append("")

        # Section 5: Key Files Reference for AI Context
        lines.append("## 5. Bản Đồ File Quan Trọng Cho AI Đọc Nhanh")
        lines.append("")
        lines.append("- `AI_HANDOFF_REPORT.md` & `results/training_state.json`: Trạng thái tiến độ huấn luyện & việc cần làm tiếp theo.")
        lines.append(f"- `results/paper_reproduction_{self.preset}.json`: Toàn bộ số liệu thực nghiệm vừa đo được.")
        lines.append("- `results/paper_tables_reference.md` & `docs/PAPER_COMPLETE_REPORT.md`: Toàn bộ bảng số liệu gốc Table 1–6 & Figure 4–12.")
        lines.append("- `docs/PAPER_EQUATION_MAPPING.md`: Ánh xạ từng phương trình Eq. 29–121 sang code.")
        lines.append("- `tests/test_paper_equations.py`: Bộ kiểm thử tự động xác minh toán học.")
        lines.append("")

        # Section 6: Recent Session Log
        history = self.state.get("session_history", [])
        if history:
            lines.append("## 6. Nhật Ký Phiên Làm Việc (Session History)")
            lines.append("")
            for entry in history[-15:]:
                lines.append(f"- `{entry['timestamp']}` — {entry['note']}")
            lines.append("")

        return "\n".join(lines)
