"""
Phase 2 — Intent-Routed Grounded QA & 3-Layer Refusal Control:
  - Step 1 (Intent Router): Qwen2.5-3B-Instruct extracts JSON `{"topic", "target_type"}`
            where `target_type` in {"theory", "example", "exercise", "summary", "all"}.
  - Step 2 (Cosine Refusal Guard): Hybrid RRF (0.7 Dense / 0.3 BM25) + `block_type` bonus +
            boilerplate exclusion + automatic linked `theory` expansion.
            If highest Cosine similarity < `cosine_refusal_threshold` (default 0.45), stop and return:
            "Tài liệu được cung cấp không đề cập đến nội dung này."
  - Step 3 (3-Level SA-CMS Synthesized Generation & Post-Verification):
            Activates all 3 adapter levels (L1/L2/L3 `.safetensors`).
            Synthesizes focused, structured answers (3-step pedagogical template for example/exercise;
            definition & key points for theory; cross-section synthesis for summary).
            Enforces valid `[Mã đoạn]` / `[Trích dẫn: Paragraph_ID]` citations via Regex and
            NLI Entailment post-check; cancels answer on failure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set
import json
import re

import torch

from sa_cms_qwen.adapter_model import SACMSAdapterWrapper
from sa_cms_qwen.config import SACMSConfig
from sa_cms_qwen.hybrid_index import HybridParagraphIndex, RetrievalHit, strip_accents_lower, tokenize_bilingual
from webapp.doc_parser import is_boilerplate_paragraph


# Matches `[Trích dẫn: Paragraph_ID]` or `[Paragraph_ID]`, including Unicode/spaced uploaded doc IDs ending in `_S##_P###`
_CITATION_TAG_RE = re.compile(
    r"\[(?:Trích dẫn:\s*)?([^\[\]\n]+?_S\d+_P\d+|[A-Za-z0-9]+_[A-Za-z0-9_\-\.]+)\]",
    re.I,
)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_NEGATION_WORDS = frozenset({"khong", "chua", "not", "never", "no", "none", "without"})

_VALID_TARGET_TYPES = frozenset({"theory", "example", "exercise", "summary", "all"})
_EXERCISE_INTENT_RE = re.compile(
    r"\b(?:bai\s*tap|giai\s*bai|de\s*bai|cau\s*hoi\s*on\s*tap|exercise|problem|solve|thuc\s*hanh|hay\s+tinh|chung\s+minh)\b",
    re.I,
)
_EXAMPLE_INTENT_RE = re.compile(
    r"\b(?:vi\s*du|minh\s*hoa|example|case\s*study|bai\s*toan\s*mau|cho\s+vi\s+du)\b",
    re.I,
)
_SUMMARY_INTENT_RE = re.compile(
    r"\b(?:tom\s*tat|tong\s*quan|tong\s*hop\s*toan|toan\s*bo\s*tai\s*lieu|noi\s*dung\s*chinh|overview|summarize|summary)\b",
    re.I,
)
_THEORY_INTENT_RE = re.compile(
    r"\b(?:ly\s*thuyet|dinh\s*nghia|dinh\s*ly|cong\s*thuc|khai\s*niem|nguyen\s*ly|kien\s*truc|la\s*gi|the\s*nao|theory|formula|definition|what\s+is)\b",
    re.I,
)


@dataclass
class IntentRoute:
    topic: str
    target_type: str  # "theory" | "example" | "exercise" | "summary" | "all"
    source: str = "rule"  # "qwen_json" | "rule"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QAResponse:
    answer: str
    refused: bool
    rejected_at_layer: Optional[int]  # None | 1 (Cosine) | 2 (Citation Regex) | 3 (NLI)
    intent: Dict[str, Any] = field(default_factory=dict)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    cited_paragraph_ids: List[str] = field(default_factory=list)
    expanded_theory_ids: List[str] = field(default_factory=list)
    nli_scores: List[Dict[str, Any]] = field(default_factory=list)
    gate_activations: Dict[str, float] = field(default_factory=dict)
    max_cosine_score: float = 0.0
    retrieval_top_score: float = 0.0
    runtime_status: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class IntentRouter:
    """
    Step 1 Intent Router: uses Qwen2.5-3B-Instruct to emit JSON `{"topic", "target_type"}`
    with a bilingual Vietnamese/English rule fallback when running offline/tiny backbone.
    """

    def __init__(self, model: SACMSAdapterWrapper) -> None:
        self.model = model

    @staticmethod
    def _parse_json_output(raw: str) -> Optional[IntentRoute]:
        if not raw:
            return None
        m = re.search(r"\{[^{}]+\}", raw, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            topic = str(obj.get("topic", "")).strip()
            ttype = str(obj.get("target_type", "all")).strip().lower()
            if ttype not in _VALID_TARGET_TYPES:
                ttype = "all"
            if topic:
                return IntentRoute(topic=topic, target_type=ttype, source="qwen_json")
        except Exception:
            return None
        return None

    @staticmethod
    def _rule_route(query: str) -> IntentRoute:
        norm = strip_accents_lower(query)
        if _EXERCISE_INTENT_RE.search(norm):
            ttype = "exercise"
        elif _EXAMPLE_INTENT_RE.search(norm):
            ttype = "example"
        elif _SUMMARY_INTENT_RE.search(norm):
            ttype = "summary"
        elif _THEORY_INTENT_RE.search(norm):
            ttype = "theory"
        else:
            ttype = "all"

        cleaned = re.sub(
            r"(?:cho\s+(?:toi|minh)\s+)?(?:xin\s+)?(?:xem\s+)?(?:giai\s+)?(?:bai\s*tap|vi\s*du|ly\s*thuyet|minh\s*hoa|tom\s*tat|tong\s*quan)\s*(?:ve|cua)?",
            " ",
            norm,
            flags=re.I,
        )
        topic = " ".join(tokenize_bilingual(cleaned)[:8]) or query.strip()[:80]
        return IntentRoute(topic=topic, target_type=ttype, source="rule")

    def route(self, query: str) -> IntentRoute:
        raw_json = self.model.generate_intent_json(query)
        parsed = self._parse_json_output(raw_json)
        if parsed is not None:
            return parsed
        return self._rule_route(query)


class NLIVerifier:
    """Layer 3 Natural Language Inference (Entailment) Post-Verifier."""

    def __init__(self, model_id: str, use_hf_nli: bool = False, device: str = "cpu") -> None:
        self.model_id = model_id
        self.use_hf_nli = use_hf_nli
        self.device = device
        self._tokenizer = None
        self._model = None
        self._entailment_idx: int = 0

    def _lazy_load_hf(self) -> bool:
        if not self.use_hf_nli:
            return False
        if self._model is not None:
            return self._model is not False
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
            self._model.to(self.device)
            self._model.eval()
            id2label = getattr(self._model.config, "id2label", {}) or {}
            for idx, lbl in id2label.items():
                if "entail" in str(lbl).lower():
                    self._entailment_idx = int(idx)
                    break
            return True
        except Exception:
            self._model = False
            return False

    @staticmethod
    def _offline_entailment_score(premise: str, hypothesis: str) -> float:
        h_clean = _CITATION_TAG_RE.sub("", hypothesis).strip()
        # Strip structural step/section labels so formatting markers do not dilute entailment
        h_clean = re.sub(
            r"^(?:#{1,4}\s+|[-*•]\s+)?(?:\*\*)?(?:\(\d\)\s*)?"
            r"(?:Cơ sở lý thuyết|Đề bài/Ví dụ|Phân tích & lời giải từng bước|"
            r"Khái niệm & Cơ sở lý thuyết|Nội dung chi tiết|Tổng hợp nội dung chính|Tóm tắt mục)"
            r"(?:\*\*)?\s*[:\-–]*\s*",
            "",
            h_clean,
            flags=re.I,
        ).strip()
        h_clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", h_clean).strip()
        h_clean = re.sub(r"^[\s:–\-]+", "", h_clean).strip()
        if not h_clean:
            return 0.0
        p_toks = set(tokenize_bilingual(premise))
        h_toks = set(tokenize_bilingual(h_clean))
        if not h_toks or not p_toks:
            return 0.0

        overlap = len(h_toks & p_toks)
        lex_ratio = overlap / len(h_toks)

        p_nums = set(_NUMBER_RE.findall(premise))
        h_nums = set(_NUMBER_RE.findall(h_clean))
        num_penalty = 0.0
        if h_nums:
            unsupported_nums = [n for n in h_nums if n not in p_nums]
            if unsupported_nums:
                num_penalty = 0.45 * (len(unsupported_nums) / len(h_nums))

        p_norm = strip_accents_lower(premise)
        h_norm = strip_accents_lower(h_clean)
        p_neg = any(f" {w} " in f" {p_norm} " for w in _NEGATION_WORDS)
        h_neg = any(f" {w} " in f" {h_norm} " for w in _NEGATION_WORDS)
        neg_penalty = 0.25 if (h_neg != p_neg and lex_ratio < 0.85) else 0.0

        return round(max(0.0, min(1.0, lex_ratio - num_penalty - neg_penalty)), 4)

    @torch.no_grad()
    def score_entailment(self, premise: str, hypothesis: str) -> float:
        h_clean = _CITATION_TAG_RE.sub("", hypothesis).strip()
        if not h_clean or not premise.strip():
            return 0.0

        if self._lazy_load_hf():
            inputs = self._tokenizer(premise, h_clean, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            return round(float(probs[self._entailment_idx].item()), 4)

        return self._offline_entailment_score(premise, h_clean)


class GroundedQAEngine:
    """
    Phase 2 Engine: Intent Routing -> RRF (0.7 Dense / 0.3 BM25) + Boilerplate Exclusion +
    Theory Expansion -> Cosine Threshold (< 0.45) -> 3-Level SA-CMS Synthesized Generation ->
    Regex Citation & NLI Entailment Post-Check.
    """

    def __init__(
        self,
        model: SACMSAdapterWrapper,
        index: HybridParagraphIndex,
        config: SACMSConfig,
        custom_generator: Optional[Callable[[str, List[RetrievalHit], IntentRoute], str]] = None,
        runtime_status_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> None:
        self.model = model
        self.index = index
        self.config = config
        self.custom_generator = custom_generator
        self.runtime_status_provider = runtime_status_provider
        self.router = IntentRouter(model)
        self.nli = NLIVerifier(
            model_id=config.nli_model_id,
            use_hf_nli=config.use_hf_nli,
            device=str(model.device),
        )

    def _build_grounded_prompt(self, query: str, hits: List[RetrievalHit], intent: IntentRoute) -> str:
        ctx_lines = []
        for h in hits:
            rel_tag = " [Lý thuyết liên kết]" if h.expanded_from_related else ""
            ctx_lines.append(
                f"Mã đoạn: {h.paragraph_id} | Mục: {h.section_title} | Loại: {h.block_type}{rel_tag}\n"
                f"Nội dung: {h.text}"
            )
        context_block = "\n\n".join(ctx_lines)

        if intent.target_type in ("example", "exercise"):
            format_rule = (
                "ĐỊNH DẠNG BẮT BUỘC (3 BƯỚC):\n"
                "(1) Cơ sở lý thuyết [Mã đoạn]: nêu định nghĩa/công thức nền tảng từ đoạn theory.\n"
                "(2) Đề bài/Ví dụ [Mã đoạn]: trích đúng đề bài hoặc ví dụ từ tài liệu.\n"
                "(3) Phân tích & lời giải từng bước [Mã đoạn]: giải thích và giải chi tiết dựa trên cơ sở lý thuyết.\n"
            )
        elif intent.target_type == "summary":
            format_rule = (
                "ĐỊNH DẠNG BẮT BUỘC (TỔNG HỢP):\n"
                "Tổng hợp ngắn gọn, mạch lạc các ý cốt lõi theo từng mục của tài liệu và đính kèm [Mã đoạn] sau mỗi ý.\n"
            )
        else:
            format_rule = (
                "ĐỊNH DẠNG BẮT BUỘC (TỔNG HỢP LÝ THUYẾT):\n"
                "Trả lời trực tiếp trọng tâm câu hỏi thành câu văn hoàn chỉnh (không chỉ dán nguyên đoạn thô) "
                "và bắt buộc gắn thẻ [Mã đoạn] sau mỗi ý trích dẫn.\n"
            )

        return (
            "Dựa DUY NHẤT vào các đoạn trích dẫn dưới đây để tổng hợp câu trả lời rõ ràng, đúng trọng tâm.\n"
            "Không sử dụng kiến thức ngoài tài liệu.\n"
            f"Nếu tài liệu không có thông tin, chỉ trả lời đúng câu: '{self.config.refusal_message}'.\n"
            f"{format_rule}\n"
            f"--- NGỮ CẢNH TÀI LIỆU ---\n{context_block}\n\n"
            f"--- CÂU HỎI (Ý định: {intent.target_type} | Chủ đề: {intent.topic}) ---\n{query}\n\n"
            "--- TRẢ LỜI ---"
        )

    @staticmethod
    def _extract_focused_sentences(text: str, q_toks: Set[str], max_sents: int = 2) -> str:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if len(sents) <= max_sents:
            return " ".join(sents)
        ranked = sorted(
            enumerate(sents),
            key=lambda it: (len(set(tokenize_bilingual(it[1])) & q_toks), -it[0]),
            reverse=True,
        )[:max_sents]
        ordered = [sents[i] for i, _ in sorted(ranked, key=lambda x: x[0])]
        return " ".join(ordered)

    @torch.no_grad()
    def _generate_answer(self, query: str, hits: List[RetrievalHit], intent: IntentRoute) -> str:
        if self.custom_generator is not None:
            return self.custom_generator(query, hits, intent)

        tok = self.model.tokenizer
        prompt = self._build_grounded_prompt(query, hits, intent)

        if hasattr(self.model.backbone, "generate") and hasattr(tok, "apply_chat_template"):
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Bạn là trợ lý học thuật SA-CMS nghiêm ngặt. Hãy tổng hợp câu trả lời mạch lạc, "
                        "đúng trọng tâm từ ngữ cảnh tài liệu được cung cấp và luôn gắn [Mã đoạn] hợp lệ."
                    ),
                },
                {"role": "user", "content": prompt},
            ]
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = tok(rendered, return_tensors="pt", truncation=True, max_length=self.config.max_seq_len * 2)
            enc = {k: v.to(self.model.device) for k, v in enc.items()}
            out_ids = self.model.backbone.generate(
                **enc,
                max_new_tokens=self.config.max_answer_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
            gen_ids = out_ids[0][enc["input_ids"].shape[1] :]
            return tok.decode(gen_ids, skip_special_tokens=True).strip()

        # Run a forward pass through the 3-level SA-CMS adapter backbone to activate gates (g1, g2, g3)
        enc = tok(prompt[:1024], return_tensors="pt", truncation=True, max_length=self.config.max_seq_len)
        _ = self.model(input_ids=enc["input_ids"].to(self.model.device))

        q_toks = set(tokenize_bilingual(query))
        if intent.target_type in ("example", "exercise"):
            theory_hits = [h for h in hits if h.block_type == "theory"]
            target_hits = [h for h in hits if h.block_type == intent.target_type] or [
                h for h in hits if h.block_type in ("example", "exercise")
            ] or hits[:1]
            t_hit = theory_hits[0] if theory_hits else hits[0]
            e_hit = target_hits[0]
            return (
                f"(1) Cơ sở lý thuyết [{t_hit.paragraph_id}]: {self._extract_focused_sentences(t_hit.text, q_toks, 2)}\n"
                f"(2) Đề bài/Ví dụ [{e_hit.paragraph_id}]: {e_hit.text}\n"
                f"(3) Phân tích & lời giải từng bước [{e_hit.paragraph_id}]: "
                f"Dựa trên cơ sở lý thuyết [{t_hit.paragraph_id}], áp dụng trực tiếp cho [{e_hit.paragraph_id}]: {e_hit.text}"
            )

        if intent.target_type == "summary":
            seen_sec: Set[str] = set()
            lines = []
            for h in hits:
                if h.section_id in seen_sec and len(lines) >= 2:
                    continue
                seen_sec.add(h.section_id)
                lines.append(
                    f"- **Tóm tắt mục** ({h.section_title}) [{h.paragraph_id}]: "
                    f"{self._extract_focused_sentences(h.text, q_toks, 2)}"
                )
                if len(lines) >= 4:
                    break
            return "\n".join(lines)

        # Focused theory / general synthesis
        primary = hits[0]
        parts = [
            f"**Khái niệm & Cơ sở lý thuyết** [{primary.paragraph_id}]: "
            f"{self._extract_focused_sentences(primary.text, q_toks, 2)}"
        ]
        if len(hits) >= 2:
            sec_h = hits[1]
            parts.append(
                f"**Nội dung chi tiết** [{sec_h.paragraph_id}]: "
                f"{self._extract_focused_sentences(sec_h.text, q_toks, 2)}"
            )
        return "\n".join(parts)

    def answer(
        self,
        query: str,
        top_k: Optional[int] = None,
        allowed_doc_ids: Optional[Set[str]] = None,
    ) -> QAResponse:
        # Activate all 3 SA-CMS adapter levels simultaneously
        self.model.set_active_levels((1, 2, 3))
        runtime_status = self.runtime_status_provider() if self.runtime_status_provider else {}

        # --- STEP 1: Intent Router ---
        intent = self.router.route(query)
        retrieval_target = "all" if intent.target_type == "summary" else intent.target_type
        search_query = intent.topic if (intent.target_type == "summary" and len(intent.topic.strip()) >= 2) else query

        k = int(top_k or self.config.top_k_retrieve)
        raw_hits = self.index.search(
            query=search_query,
            top_k=k + 3,
            allowed_doc_ids=allowed_doc_ids,
            target_type=retrieval_target,
            expand_related_theory=True,
        )
        # Runtime boilerplate safeguard (in case legacy/unfiltered index is loaded)
        hits = [
            h for h in raw_hits
            if not is_boilerplate_paragraph(h.text, section_title=h.section_title)
        ] or raw_hits
        # Keep top_k primary hits + any expanded linked theory hits
        primary_hits = [h for h in hits if not h.expanded_from_related][:k]
        expanded_hits = [h for h in hits if h.expanded_from_related]
        hits = primary_hits + expanded_hits

        max_cosine = max((h.dense_score for h in hits), default=0.0)
        top_rrf = hits[0].rrf_score if hits else 0.0
        expanded_ids = [h.paragraph_id for h in expanded_hits]

        # --- STEP 2: Cosine Similarity Refusal Guard (< 0.45 with HF embedding; calibrated with offline hash) ---
        # For generic whole-document summaries ("tóm tắt toàn bộ tài liệu") with active documents,
        # allow summary synthesis when no specific out-of-domain topic fails cosine check.
        is_generic_doc_summary = (
            intent.target_type == "summary"
            and len(tokenize_bilingual(intent.topic)) <= 2
            and bool(hits)
        )
        # In offline hash fallback, verify genuine lexical grounding when cosine is moderate (prevents hash collisions)
        offline_ungrounded = False
        if hits and not self.config.use_hf_embedding and not is_generic_doc_summary:
            q_content_toks = set(tokenize_bilingual(intent.topic or query))
            top_hit_toks = set(tokenize_bilingual(f"{hits[0].section_title} {hits[0].text}"))
            lex_cov = (len(q_content_toks & top_hit_toks) / len(q_content_toks)) if q_content_toks else 0.0
            if max_cosine < 0.30 and hits[0].bm25_score <= 0.0 and lex_cov < 0.40:
                offline_ungrounded = True

        if not hits or offline_ungrounded or (not is_generic_doc_summary and max_cosine < self.config.cosine_refusal_threshold):
            return QAResponse(
                answer=self.config.refusal_message,
                refused=True,
                rejected_at_layer=1,
                intent=intent.to_dict(),
                citations=[],
                expanded_theory_ids=[],
                gate_activations=self.model.get_gate_activations(),
                max_cosine_score=max_cosine,
                retrieval_top_score=top_rrf,
                runtime_status=runtime_status,
            )

        # --- STEP 3a: Generation with 3-Level SA-CMS & Regex Citation Verification ---
        raw_answer = self._generate_answer(query, hits, intent).strip()
        gates = self.model.get_gate_activations()

        if not raw_answer or self.config.refusal_message.lower() in raw_answer.lower():
            return QAResponse(
                answer=self.config.refusal_message,
                refused=True,
                rejected_at_layer=2,
                intent=intent.to_dict(),
                citations=[h.to_dict() for h in hits],
                expanded_theory_ids=expanded_ids,
                gate_activations=gates,
                max_cosine_score=max_cosine,
                retrieval_top_score=top_rrf,
                runtime_status=runtime_status,
            )

        hit_map = {h.paragraph_id: h for h in hits}
        cited_ids = _CITATION_TAG_RE.findall(raw_answer)
        valid_cited_ids = [pid for pid in cited_ids if pid in hit_map]
        if not valid_cited_ids:
            return QAResponse(
                answer=self.config.refusal_message,
                refused=True,
                rejected_at_layer=2,
                intent=intent.to_dict(),
                citations=[h.to_dict() for h in hits],
                cited_paragraph_ids=[],
                expanded_theory_ids=expanded_ids,
                gate_activations=gates,
                max_cosine_score=max_cosine,
                retrieval_top_score=top_rrf,
                runtime_status=runtime_status,
            )

        # --- STEP 3b: NLI Entailment Post-Verification ---
        nli_results: List[Dict[str, Any]] = []
        segments = [seg.strip() for seg in re.split(r"\n+", raw_answer) if seg.strip()]
        for seg in segments:
            seg_cites = [pid for pid in _CITATION_TAG_RE.findall(seg) if pid in hit_map]
            target_pids = seg_cites if seg_cites else valid_cited_ids[:1]
            premise = "\n".join(f"{hit_map[pid].section_title}\n{hit_map[pid].text}" for pid in target_pids)
            score = self.nli.score_entailment(premise=premise, hypothesis=seg)
            nli_results.append(
                {
                    "claim": _CITATION_TAG_RE.sub("", seg).strip()[:200],
                    "paragraph_ids": target_pids,
                    "entailment_score": score,
                    "supported": score >= self.config.nli_entailment_threshold,
                }
            )

        if not nli_results or any(not r["supported"] for r in nli_results):
            return QAResponse(
                answer=self.config.refusal_message,
                refused=True,
                rejected_at_layer=3,
                intent=intent.to_dict(),
                citations=[hit_map[pid].to_dict() for pid in dict.fromkeys(valid_cited_ids)],
                cited_paragraph_ids=list(dict.fromkeys(valid_cited_ids)),
                expanded_theory_ids=expanded_ids,
                nli_scores=nli_results,
                gate_activations=gates,
                max_cosine_score=max_cosine,
                retrieval_top_score=top_rrf,
                runtime_status=runtime_status,
            )

        return QAResponse(
            answer=raw_answer,
            refused=False,
            rejected_at_layer=None,
            intent=intent.to_dict(),
            citations=[hit_map[pid].to_dict() for pid in dict.fromkeys(valid_cited_ids)],
            cited_paragraph_ids=list(dict.fromkeys(valid_cited_ids)),
            expanded_theory_ids=expanded_ids,
            nli_scores=nli_results,
            gate_activations=gates,
            max_cosine_score=max_cosine,
            retrieval_top_score=top_rrf,
            runtime_status=runtime_status,
        )
