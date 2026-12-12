"""
Phase 1d — Multi-Timescale Ingestion & Self-Study QA Consolidation:
  - Paragraph boundary: accumulate LM gradients -> step Level 1 (Paragraph adapter).
  - Section boundary:   generate Section Self-Study QA pairs -> compute Answer-masked QA loss
                        -> step Level 2 (Section adapter) -> RESET Level 1 to 0.
  - Document boundary:  generate Document Self-Study QA pairs -> compute Answer-masked QA loss
                        -> step Level 3 (Document adapter) -> ready for `.safetensors` persistence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import re

import torch

from sa_cms_qwen.adapter_model import SACMSAdapterWrapper
from sa_cms_qwen.config import SACMSConfig
from sa_cms_qwen.structure_parser import DocumentNode, SectionNode


@dataclass
class SelfStudyPair:
    level: int  # 2 (Section) or 3 (Document)
    scope_id: str  # section_id or doc_id
    question: str
    answer: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IngestionReport:
    doc_id: str
    doc_name: str
    version: int
    sections_count: int
    paragraphs_count: int
    l1_updates: int
    l1_resets: int
    l2_updates: int
    l3_updates: int
    self_study_l2_pairs: int
    self_study_l3_pairs: int
    mean_lm_loss: float
    mean_self_study_loss: float
    gate_activations: Dict[str, float] = field(default_factory=dict)
    self_study_samples: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SelfStudyQAGenerator:
    """
    Uses the Qwen2.5-3B-Instruct backbone to self-generate QA pairs from a Section (L2)
    or Document (L3), with a deterministic extractive fallback when running offline/tiny tests.
    """

    _QA_PAIR_RE = re.compile(
        r"(?:Q|Câu hỏi)\s*\d*\s*:\s*(.+?)\s*(?:\n+|\s+)(?:A|Trả lời)\s*\d*\s*:\s*(.+?)(?=\n(?:Q|Câu hỏi)\s*\d*\s*:|\Z)",
        re.I | re.S,
    )

    def __init__(self, model: SACMSAdapterWrapper, config: SACMSConfig, use_llm_generation: bool = True) -> None:
        self.model = model
        self.config = config
        self.use_llm_generation = use_llm_generation

    @torch.no_grad()
    def _generate_via_backbone(self, prompt: str) -> str:
        tok = self.model.tokenizer
        if not hasattr(self.model.backbone, "generate") or not hasattr(tok, "apply_chat_template"):
            return ""
        try:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Bạn là trợ lý tạo dữ liệu tự học. Từ đoạn văn bản cung cấp, hãy tạo các cặp "
                        "Hỏi-Đáp ngắn gọn, bám sát hoàn toàn nội dung theo đúng định dạng:\n"
                        "Q: <câu hỏi>\nA: <câu trả lời>"
                    ),
                },
                {"role": "user", "content": prompt},
            ]
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(rendered, return_tensors="pt", truncation=True, max_length=self.config.max_seq_len)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            out_ids = self.model.backbone.generate(
                **inputs,
                max_new_tokens=self.config.self_study_max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
            gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
            return tok.decode(gen_ids, skip_special_tokens=True).strip()
        except Exception:
            return ""

    @staticmethod
    def _fallback_section_pairs(sec: SectionNode, max_pairs: int) -> List[SelfStudyPair]:
        text = " ".join(p.text for p in sec.paragraphs).strip()
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= 20]
        pairs: List[SelfStudyPair] = []
        if sents:
            pairs.append(
                SelfStudyPair(
                    level=2,
                    scope_id=sec.section_id,
                    question=f"Nội dung chính của mục '{sec.title}' là gì?",
                    answer=" ".join(sents[:2])[:320],
                )
            )
        num_sents = [s for s in sents if re.search(r"\d+(?:\.\d+)?%?", s)]
        if len(pairs) < max_pairs and num_sents:
            pairs.append(
                SelfStudyPair(
                    level=2,
                    scope_id=sec.section_id,
                    question=f"Mục '{sec.title}' đề cập đến những số liệu hoặc thông số cụ thể nào?",
                    answer=num_sents[0][:300],
                )
            )
        if not pairs and text:
            pairs.append(
                SelfStudyPair(
                    level=2,
                    scope_id=sec.section_id,
                    question=f"Tóm tắt thông tin trong mục '{sec.title}'?",
                    answer=text[:300],
                )
            )
        return pairs[:max_pairs]

    @staticmethod
    def _fallback_document_pairs(doc: DocumentNode, max_pairs: int) -> List[SelfStudyPair]:
        titles = [s.title for s in doc.sections if s.title]
        pairs: List[SelfStudyPair] = []
        if titles:
            pairs.append(
                SelfStudyPair(
                    level=3,
                    scope_id=doc.doc_id,
                    question=f"Tài liệu '{doc.doc_name}' gồm những mục chính nào?",
                    answer="Tài liệu gồm các mục chính: " + "; ".join(titles[:8]) + ".",
                )
            )
        for sec in doc.sections[: max(1, max_pairs - len(pairs))]:
            if sec.paragraphs:
                pairs.append(
                    SelfStudyPair(
                        level=3,
                        scope_id=doc.doc_id,
                        question=f"Trong tài liệu '{doc.doc_name}', mục '{sec.title}' trình bày điều gì?",
                        answer=sec.paragraphs[0].text[:300],
                    )
                )
        return pairs[:max_pairs]

    def generate_for_section(self, sec: SectionNode) -> List[SelfStudyPair]:
        max_pairs = self.config.self_study_pairs_per_section
        if self.use_llm_generation:
            prompt = (
                f"Tạo {max_pairs} cặp Q/A ngắn gọn cho mục '{sec.title}':\n\n"
                f"{sec.full_text()[:1800]}"
            )
            raw = self._generate_via_backbone(prompt)
            parsed = [
                SelfStudyPair(level=2, scope_id=sec.section_id, question=m.group(1).strip(), answer=m.group(2).strip())
                for m in self._QA_PAIR_RE.finditer(raw)
                if m.group(1).strip() and m.group(2).strip()
            ]
            if parsed:
                return parsed[:max_pairs]
        return self._fallback_section_pairs(sec, max_pairs=max_pairs)

    def generate_for_document(self, doc: DocumentNode) -> List[SelfStudyPair]:
        max_pairs = self.config.self_study_pairs_per_doc
        if self.use_llm_generation:
            overview = "\n".join(
                f"- {s.title}: {s.paragraphs[0].text[:220]}"
                for s in doc.sections[:8]
                if s.paragraphs
            )
            prompt = (
                f"Tạo {max_pairs} cặp Q/A tổng hợp toàn tài liệu '{doc.doc_name}':\n\n{overview}"
            )
            raw = self._generate_via_backbone(prompt)
            parsed = [
                SelfStudyPair(level=3, scope_id=doc.doc_id, question=m.group(1).strip(), answer=m.group(2).strip())
                for m in self._QA_PAIR_RE.finditer(raw)
                if m.group(1).strip() and m.group(2).strip()
            ]
            if parsed:
                return parsed[:max_pairs]
        return self._fallback_document_pairs(doc, max_pairs=max_pairs)


class SACMSIngestor:
    """
    Phase 1 Engine: performs structure-aligned multi-timescale gradient updates
    with Level-1 section reset and Level-2/Level-3 Self-Study QA consolidation.
    """

    def __init__(
        self,
        model: SACMSAdapterWrapper,
        config: SACMSConfig,
        use_llm_self_study: bool = True,
    ) -> None:
        self.model = model
        self.config = config
        self.qa_gen = SelfStudyQAGenerator(model, config, use_llm_generation=use_llm_self_study)

    def _compute_lm_loss(self, text: str) -> Optional[torch.Tensor]:
        tok = self.model.tokenizer
        enc = tok(text, return_tensors="pt", truncation=True, max_length=self.config.max_seq_len)
        input_ids = enc["input_ids"].to(self.model.device)
        if input_ids.shape[1] < 2:
            return None
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.model.device)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        return out.loss

    def _compute_qa_loss(self, question: str, answer: str) -> Optional[torch.Tensor]:
        """Computes supervised QA loss masked with -100 on the question prompt tokens."""
        tok = self.model.tokenizer
        q_prefix = f"Câu hỏi: {question}\nTrả lời: "
        full_text = q_prefix + answer

        q_ids = tok(q_prefix, return_tensors="pt", truncation=True, max_length=self.config.max_seq_len // 2)["input_ids"]
        full_enc = tok(full_text, return_tensors="pt", truncation=True, max_length=self.config.max_seq_len)
        input_ids = full_enc["input_ids"].to(self.model.device)
        if input_ids.shape[1] < 3:
            return None

        labels = input_ids.clone()
        mask_len = min(q_ids.shape[1], input_ids.shape[1] - 1)
        labels[:, :mask_len] = -100

        attention_mask = full_enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.model.device)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        return out.loss

    def ingest_document(self, doc: DocumentNode) -> IngestionReport:
        self.model.set_active_levels((1, 2, 3))
        l1_before = self.model.update_counts[1]
        l1_resets_before = self.model.reset_counts[1]
        l2_before = self.model.update_counts[2]
        l3_before = self.model.update_counts[3]

        lm_losses: List[float] = []
        ss_losses: List[float] = []
        ss_l2_all: List[SelfStudyPair] = []
        ss_l3_all: List[SelfStudyPair] = []
        para_count = 0

        for sec in doc.sections:
            # --- Paragraph Loop (Level 1 updates at end of every paragraph) ---
            for para in sec.paragraphs:
                para_count += 1
                loss = self._compute_lm_loss(f"[{sec.title}]\n{para.text}")
                if loss is not None and torch.isfinite(loss):
                    lm_losses.append(float(loss.detach().item()))
                    # Accumulate into all 3 timescales; step Level 1 immediately at paragraph end
                    self.model.accumulate_level_gradients(loss, levels=(1, 2, 3), weight=1.0)
                    self.model.step_level(1)

            # --- Section Boundary: Self-Study QA -> Step Level 2 -> Reset Level 1 to 0 ---
            sec_pairs = self.qa_gen.generate_for_section(sec)
            ss_l2_all.extend(sec_pairs)
            for pair in sec_pairs:
                qa_loss = self._compute_qa_loss(pair.question, pair.answer)
                if qa_loss is not None and torch.isfinite(qa_loss):
                    ss_losses.append(float(qa_loss.detach().item()))
                    self.model.accumulate_level_gradients(qa_loss, levels=(2,), weight=1.0)

            self.model.step_level(2)
            self.model.reset_level(1)  # Reset Level 1 (Paragraph) back to 0 at Section end

        # --- Document Boundary: Self-Study QA -> Step Level 3 (Persistent) ---
        doc_pairs = self.qa_gen.generate_for_document(doc)
        ss_l3_all.extend(doc_pairs)
        for pair in doc_pairs:
            qa_loss = self._compute_qa_loss(pair.question, pair.answer)
            if qa_loss is not None and torch.isfinite(qa_loss):
                ss_losses.append(float(qa_loss.detach().item()))
                self.model.accumulate_level_gradients(qa_loss, levels=(3,), weight=1.0)

        self.model.step_level(3)

        return IngestionReport(
            doc_id=doc.doc_id,
            doc_name=doc.doc_name,
            version=doc.version,
            sections_count=len(doc.sections),
            paragraphs_count=para_count,
            l1_updates=self.model.update_counts[1] - l1_before,
            l1_resets=self.model.reset_counts[1] - l1_resets_before,
            l2_updates=self.model.update_counts[2] - l2_before,
            l3_updates=self.model.update_counts[3] - l3_before,
            self_study_l2_pairs=len(ss_l2_all),
            self_study_l3_pairs=len(ss_l3_all),
            mean_lm_loss=round(sum(lm_losses) / max(1, len(lm_losses)), 4),
            mean_self_study_loss=round(sum(ss_losses) / max(1, len(ss_losses)), 4),
            gate_activations=self.model.get_gate_activations(),
            self_study_samples=[p.to_dict() for p in (ss_l2_all + ss_l3_all)],
        )
