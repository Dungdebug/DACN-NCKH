/* ==========================================================================
   Struct-HOPE Study Studio v6.0 — Google NotebookLM-Style Offline Client
   100% Zero-LLM Frontend Controller:
   - Right Collapsible Study Studio Drawer (Mindmap SVG, 2-Doc Compare,
     Grounded Quiz & Timed Exam Builder, Chat-Session Summary)
   - Strict Single-Doc Focus Lock Banner (0.00% Cross-Doc Leakage)
   - Dashboard Algorithm Lineage & Ablation Proof Panel (#benchAlgoPanel)
   ========================================================================== */

(function () {
  "use strict";

  const $id = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderStudioMd(str) {
    const raw = String(str ?? "");
    const fn = hooks().renderInlineMarkdown;
    if (typeof fn === "function") {
      return raw.split("\n").map((line) => fn(line)).join("<br/>");
    }
    return esc(raw)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
      .replace(/\n/g, "<br/>");
  }

  function hooks() {
    return window._hopeStudioHooks || {};
  }

  function toast(msg) {
    if (typeof hooks().showToast === "function") hooks().showToast(msg);
  }

  const studioState = {
    open: true,
    activeTab: "mindmap", // "mindmap" | "compare" | "quiz" | "summary"
    focusDocId: null,
    preFocusDocIds: null,
    lastMindmap: null,
    lastCompare: null,
    lastQuiz: null,
    userAnswers: {},
    examTimerId: null,
    examSecondsLeft: 0,
    lastSummary: null,
    algoMapLoaded: false,
  };

  // DOM refs
  const studioPanel = $id("studioPanel");
  const toggleStudioBtn = $id("toggleStudioBtn");
  const closeStudioBtn = $id("closeStudioBtn");
  const studioTabBtns = document.querySelectorAll(".studio-tab-btn");
  const studioPanes = document.querySelectorAll(".studio-tab-pane");
  const focusBanner = $id("focusScopeBanner");
  const focusBannerText = $id("focusScopeText");
  const clearFocusBtn = $id("clearFocusBtn");

  // Mindmap refs
  const mmDocSelect = $id("studioMindmapDocSelect");
  const mmRunBtn = $id("studioMindmapRunBtn");
  const mmCopyMermaidBtn = $id("studioMindmapCopyMermaidBtn");
  const mmOutput = $id("studioMindmapOutput");
  const mmTelemetry = $id("studioMindmapTelemetry");

  // Compare refs
  const cmpDocASelect = $id("studioCompareDocA");
  const cmpDocBSelect = $id("studioCompareDocB");
  const cmpRunBtn = $id("studioCompareRunBtn");
  const cmpOutput = $id("studioCompareOutput");
  const cmpTelemetry = $id("studioCompareTelemetry");

  // Quiz / Exam refs
  const quizModeSelect = $id("studioQuizMode");
  const quizCountSelect = $id("studioQuizCount");
  const quizRunBtn = $id("studioQuizRunBtn");
  const quizExportBtn = $id("studioQuizExportBtn");
  const quizTimerBadge = $id("studioQuizTimer");
  const quizOutput = $id("studioQuizOutput");
  const quizTelemetry = $id("studioQuizTelemetry");

  // Chat Summary & Multi-Doc Summary refs
  const sumRunBtn = $id("studioSummaryRunBtn");
  const multiDocSumBtn = $id("studioMultiDocSumBtn");
  const sumCopyBtn = $id("studioSummaryCopyBtn");
  const sumOutput = $id("studioSummaryOutput");
  const sumTelemetry = $id("studioSummaryTelemetry");
  const composerSummarizeBtn = $id("summarizeChatBtn");

  // Dashboard Algorithm Map refs
  const algoLayersHost = $id("benchAlgoLayersHost");
  const algoAblationHost = $id("benchAlgoAblationHost");
  const algoStudioEvalHost = $id("benchAlgoStudioEvalHost");
  const algoRefreshBtn = $id("benchAlgoRefreshBtn");

  // ========================================================================
  // Drawer Open/Close & Tab Switch
  // ========================================================================
  function setStudioOpen(isOpen) {
    studioState.open = Boolean(isOpen);
    if (studioPanel) studioPanel.classList.toggle("collapsed", !studioState.open);
    if (toggleStudioBtn) toggleStudioBtn.classList.toggle("active", studioState.open);
  }

  function setStudioTab(tab) {
    studioState.activeTab = tab;
    studioTabBtns.forEach((b) => {
      const act = b.getAttribute("data-studio-tab") === tab;
      b.classList.toggle("active", act);
      b.setAttribute("aria-selected", String(act));
    });
    studioPanes.forEach((p) => {
      p.classList.toggle("hidden", p.getAttribute("data-studio-pane") !== tab);
    });
    if (!studioState.open) setStudioOpen(true);
  }

  if (toggleStudioBtn) {
    toggleStudioBtn.addEventListener("click", () => setStudioOpen(!studioState.open));
  }
  if (closeStudioBtn) {
    closeStudioBtn.addEventListener("click", () => setStudioOpen(false));
  }
  studioTabBtns.forEach((btn) => {
    btn.addEventListener("click", () => setStudioTab(btn.getAttribute("data-studio-tab")));
  });
  if (composerSummarizeBtn) {
    composerSummarizeBtn.addEventListener("click", () => {
      setStudioTab("summary");
      runChatSummary();
    });
  }

  // ========================================================================
  // Sync Document Selectors & Strict Focus Lock (0.00% Cross-Doc Leakage)
  // ========================================================================
  function syncStudioDocs() {
    const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
    const docs = st.documents || [];
    const enabledDocs = docs.filter((d) => d.enabled);

    // Update Focus Lock banner if strictly 1 doc is locked
    if (enabledDocs.length === 1 && studioState.focusDocId === enabledDocs[0].doc_id) {
      if (focusBanner && focusBannerText) {
        focusBannerText.textContent = `Focus 1 tài liệu: ${enabledDocs[0].name.split(" (")[0]} • Khóa 0% rò rỉ`;
        focusBanner.classList.remove("hidden");
      }
    } else {
      if (enabledDocs.length !== 1) studioState.focusDocId = null;
      if (focusBanner) focusBanner.classList.add("hidden");
    }

    const populate = (sel, preferredId, fallbackIdx) => {
      if (!sel) return;
      const prev = sel.value;
      sel.innerHTML = "";
      docs.forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.doc_id;
        opt.textContent = `${d.enabled ? "● " : "○ "}${d.name.split(" (")[0]} (${d.num_chunks} đoạn)`;
        sel.appendChild(opt);
      });
      if (preferredId && docs.some((d) => d.doc_id === preferredId)) {
        sel.value = preferredId;
      } else if (prev && docs.some((d) => d.doc_id === prev)) {
        sel.value = prev;
      } else if (enabledDocs[fallbackIdx]) {
        sel.value = enabledDocs[fallbackIdx].doc_id;
      } else if (docs[fallbackIdx]) {
        sel.value = docs[fallbackIdx].doc_id;
      }
    };

    populate(mmDocSelect, studioState.focusDocId || (enabledDocs[0] && enabledDocs[0].doc_id), 0);
    populate(cmpDocASelect, enabledDocs[0] && enabledDocs[0].doc_id, 0);
    populate(cmpDocBSelect, (enabledDocs[1] && enabledDocs[1].doc_id) || (docs[1] && docs[1].doc_id), Math.min(1, Math.max(0, docs.length - 1)));
  }

  async function focusSingleDocument(docId) {
    const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
    if (!studioState.focusDocId) {
      const prevIds = (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
      if (prevIds.length > 0 && !(prevIds.length === 1 && prevIds[0] === docId)) {
        studioState.preFocusDocIds = prevIds;
      }
    }
    const res = await fetch("/api/documents/batch-toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "ids", doc_ids: [docId] }),
    });
    if (res.ok) {
      studioState.focusDocId = docId;
      if (typeof hooks().fetchHealthAndDocs === "function") {
        await hooks().fetchHealthAndDocs();
      }
      toast("Đã khóa Focus 1 tài liệu (0% rò rỉ xuyên tài liệu)");
    }
  }

  if (clearFocusBtn) {
    clearFocusBtn.addEventListener("click", async () => {
      studioState.focusDocId = null;
      const restoreIds =
        Array.isArray(studioState.preFocusDocIds) && studioState.preFocusDocIds.length
          ? studioState.preFocusDocIds
          : null;
      studioState.preFocusDocIds = null;
      await fetch("/api/documents/batch-toggle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(restoreIds ? { mode: "ids", doc_ids: restoreIds } : { mode: "all" }),
      });
      if (typeof hooks().fetchHealthAndDocs === "function") {
        await hooks().fetchHealthAndDocs();
      }
      toast(restoreIds ? `Đã khôi phục ${restoreIds.length} tài liệu trước đó` : "Đã mở lại toàn bộ tài liệu");
    });
  }

  // ========================================================================
  // 1. Mindmap / Interactive Concept Tree (SA-CMS + Head 2 + Head 1 + MMR)
  // ========================================================================
  function renderMindmap(data) {
    studioState.lastMindmap = data;
    if (mmCopyMermaidBtn) mmCopyMermaidBtn.disabled = !data.mermaid;
    if (mmTelemetry) {
      const tel = data.telemetry || {};
      const heads = ((tel.provenance || {}).neural || []).join(" • ") || "SA-CMS + TF-IDF/MMR";
      mmTelemetry.innerHTML = `<span class="studio-badge">${esc(tel.node_count || 0)} nút</span>
        <span class="studio-badge">${esc(tel.cross_links || 0)} liên kết chéo H1</span>
        <span class="studio-badge">${esc(tel.latency_ms || 0)} ms</span>
        <div class="studio-prov-line">Thuật toán: ${esc(heads)}</div>`;
    }

    const nodes = data.nodes || [];
    const edges = data.edges || [];
    if (!nodes.length) {
      mmOutput.innerHTML = `<div class="studio-empty">Không trích xuất được cấu trúc mục lục từ tài liệu này.</div>`;
      return;
    }

    // Group children by parent_id for interactive collapsible NotebookLM mindmap tree
    const byParent = {};
    const nodeMap = {};
    nodes.forEach((n) => {
      nodeMap[n.id] = n;
      const p = n.parent_id || "__root__";
      if (!byParent[p]) byParent[p] = [];
      byParent[p].push(n);
    });

    const semanticLinks = edges.filter((e) => e.kind === "semantic_link");

    function renderBranch(node, depth) {
      const kids = byParent[node.id] || [];
      const hasKids = kids.length > 0;
      const kpiHtml = (node.kpis || [])
        .map((k) => `<span class="mm-kpi-chip">${esc(k)}</span>`)
        .join("");
      const parentNode = node.parent_id ? nodeMap[node.parent_id] : null;
      const askPrompt =
        node.type === "document"
          ? `Tóm tắt tổng quan nội dung chính của tài liệu "${data.doc_name}"?`
          : node.type === "concept" && parentNode
            ? `Trong tài liệu "${data.doc_name}", giải thích chi tiết mục "${parentNode.full_label}" liên quan đến "${node.full_label}"?`
            : `Trong tài liệu "${data.doc_name}", giải thích chi tiết và nêu số liệu chính của mục "${node.full_label}"?`;

      return `
        <div class="mm-node mm-type-${esc(node.type)}" style="--mm-depth:${depth}">
          <div class="mm-node-card" data-ask="${esc(askPrompt)}" data-doc-id="${esc(data.doc_id)}" title="Nhấn để hỏi trực tiếp trên tài liệu này (khóa 0% rò rỉ)">
            <div class="mm-node-head">
              <span class="mm-dot mm-dot-${esc(node.type)}"></span>
              <span class="mm-label">${esc(node.label)}</span>
              ${node.page_start ? `<span class="mm-page">tr.${esc(node.page_start)}</span>` : ""}
            </div>
            ${node.summary && node.type !== "concept" ? `<div class="mm-summary">${esc(node.summary)}</div>` : ""}
            ${kpiHtml ? `<div class="mm-kpi-row">${kpiHtml}</div>` : ""}
          </div>
          ${hasKids ? `<div class="mm-children">${kids.map((k) => renderBranch(k, depth + 1)).join("")}</div>` : ""}
        </div>
      `;
    }

    const roots = byParent["__root__"] || [nodes[0]];
    let html = `<div class="mm-tree">${roots.map((r) => renderBranch(r, 0)).join("")}</div>`;

    if (semanticLinks.length) {
      html += `<div class="mm-cross-box">
        <div class="mm-cross-title">Liên kết ngữ nghĩa chéo (Head 1 Cosine ≥ 0.68)</div>
        ${semanticLinks
          .slice(0, 8)
          .map((ed) => {
            const a = nodeMap[ed.source];
            const b = nodeMap[ed.target];
            if (!a || !b) return "";
            return `<div class="mm-cross-item"><span>${esc(a.label)}</span> ⇄ <span>${esc(b.label)}</span> <b>(${ed.weight})</b></div>`;
          })
          .join("")}
      </div>`;
    }

    mmOutput.innerHTML = html;
    mmOutput.querySelectorAll(".mm-node-card").forEach((card) => {
      card.addEventListener("click", () => {
        const prompt = card.getAttribute("data-ask");
        const scopedDocId = card.getAttribute("data-doc-id") || data.doc_id;
        if (prompt && typeof hooks().sendPrompt === "function") {
          hooks().sendPrompt(prompt, scopedDocId ? { activeDocIds: [scopedDocId] } : {});
        }
      });
    });
  }

  async function runMindmap() {
    const docId = mmDocSelect && mmDocSelect.value;
    if (!docId) {
      toast("Hãy tải lên hoặc chọn 1 tài liệu trước.");
      return;
    }
    mmRunBtn.disabled = true;
    mmOutput.innerHTML = `<div class="studio-loading">Đang dựng sơ đồ cấu trúc (SA-CMS + Head 2 + Head 1)...</div>`;
    try {
      const res = await fetch(`/api/studio/mindmap/${encodeURIComponent(docId)}?max_depth=3&max_concepts=3`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi tạo sơ đồ");
      renderMindmap(data);
    } catch (err) {
      mmOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    } finally {
      mmRunBtn.disabled = false;
    }
  }

  if (mmRunBtn) mmRunBtn.addEventListener("click", runMindmap);
  if (mmCopyMermaidBtn) {
    mmCopyMermaidBtn.addEventListener("click", () => {
      if (studioState.lastMindmap && studioState.lastMindmap.mermaid) {
        navigator.clipboard?.writeText(studioState.lastMindmap.mermaid);
        toast("Đã sao chép mã sơ đồ Mermaid");
      }
    });
  }

  // ========================================================================
  // 2. Compare 2 Documents (Head 1 Bipartite + SA-CMS Conflict + Head 6)
  // ========================================================================
  function renderCompare(data) {
    studioState.lastCompare = data;
    const sum = data.summary || {};
    const tel = data.telemetry || {};
    if (cmpTelemetry) {
      cmpTelemetry.innerHTML = `
        <span class="studio-badge">${sum.aligned_count || 0} mục ghép</span>
        <span class="studio-badge danger">${sum.conflict_count || 0} mâu thuẫn</span>
        <span class="studio-badge warn">${sum.modified_count || 0} chỉnh sửa</span>
        <span class="studio-badge ok">${sum.shared_count || 0} đồng nhất</span>
        <span class="studio-badge">${tel.latency_ms || 0} ms</span>
        <div class="studio-prov-line">${esc((tel.provenance?.neural || []).join(" • "))}</div>
      `;
    }

    const statusMeta = {
      conflict: { cls: "danger", label: "Mâu thuẫn / Lệch số liệu" },
      modified: { cls: "warn", label: "Bổ sung / Chỉnh sửa" },
      shared: { cls: "ok", label: "Đồng nhất" },
      insufficient_context: { cls: "muted", label: "Chưa đủ ngữ cảnh" },
    };

    const rowsHtml = (data.aligned_rows || [])
      .map((r) => {
        const sm = statusMeta[r.status] || statusMeta.modified;
        return `
          <div class="cmp-card cmp-${sm.cls}">
            <div class="cmp-card-head">
              <span class="cmp-topic">${esc(r.topic)}</span>
              <span class="studio-badge ${sm.cls}">${sm.label} (${Math.round((r.similarity || 0) * 100)}%)</span>
            </div>
            <div class="cmp-reason">${renderStudioMd(r.reason)}</div>
            <div class="cmp-cols">
              <div class="cmp-col">
                <div class="cmp-col-title">A • ${esc(r.doc_a.section)} (tr.${r.doc_a.page_start})</div>
                <div class="cmp-col-body">${renderStudioMd(r.doc_a.excerpt)}</div>
              </div>
              <div class="cmp-col">
                <div class="cmp-col-title">B • ${esc(r.doc_b.section)} (tr.${r.doc_b.page_start})</div>
                <div class="cmp-col-body">${renderStudioMd(r.doc_b.excerpt)}</div>
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    const uniqueHtml = (title, list) =>
      list && list.length
        ? `<div class="cmp-unique-box">
            <div class="cmp-unique-title">${esc(title)} (${list.length} mục)</div>
            <ul>${list.slice(0, 6).map((u) => `<li><b>${esc(u.section)}</b>: ${renderStudioMd(u.excerpt)}</li>`).join("")}</ul>
          </div>`
        : "";

    cmpOutput.innerHTML =
      (rowsHtml || `<div class="studio-empty">Hai tài liệu không có mục nào vượt ngưỡng tương đồng (0.28) — xem phần khác biệt hoàn toàn bên dưới.</div>`) +
      uniqueHtml(`Chỉ có ở A (${data.doc_a.name})`, data.unique_a) +
      uniqueHtml(`Chỉ có ở B (${data.doc_b.name})`, data.unique_b);
  }

  async function runCompare() {
    const a = cmpDocASelect && cmpDocASelect.value;
    const b = cmpDocBSelect && cmpDocBSelect.value;
    if (!a || !b || a === b) {
      toast("Hãy chọn 2 tài liệu khác nhau để so sánh.");
      return;
    }
    cmpRunBtn.disabled = true;
    cmpOutput.innerHTML = `<div class="studio-loading">Đang ghép mục & đối chiếu mâu thuẫn (Head 1 + SA-CMS + Head 6)...</div>`;
    try {
      const res = await fetch("/api/studio/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_a_id: a, doc_b_id: b, max_sections: 16 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi so sánh 2 tài liệu");
      renderCompare(data);
    } catch (err) {
      cmpOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    } finally {
      cmpRunBtn.disabled = false;
    }
  }

  if (cmpRunBtn) cmpRunBtn.addEventListener("click", runCompare);

  // ========================================================================
  // 3. Grounded MCQ Quiz & Timed Exam Builder + Weak-Section Diagnostic
  // ========================================================================
  function stopExamTimer() {
    if (studioState.examTimerId) {
      clearInterval(studioState.examTimerId);
      studioState.examTimerId = null;
    }
    if (quizTimerBadge) quizTimerBadge.classList.add("hidden");
  }

  function startExamTimer(minutes) {
    stopExamTimer();
    studioState.examSecondsLeft = Math.max(60, Math.round(minutes * 60));
    if (!quizTimerBadge) return;
    quizTimerBadge.classList.remove("hidden");
    const tick = () => {
      const m = Math.floor(studioState.examSecondsLeft / 60);
      const s = studioState.examSecondsLeft % 60;
      quizTimerBadge.textContent = `⏱ ${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
      if (studioState.examSecondsLeft <= 0) {
        stopExamTimer();
        submitQuizGrade();
        toast("Hết giờ làm bài! Hệ thống đã tự động chấm điểm.");
      }
      studioState.examSecondsLeft -= 1;
    };
    tick();
    studioState.examTimerId = setInterval(tick, 1000);
  }

  function renderQuiz(data) {
    studioState.lastQuiz = data;
    studioState.userAnswers = {};
    if (quizExportBtn) quizExportBtn.disabled = !data.export_markdown;
    const tel = data.telemetry || {};
    if (quizTelemetry) {
      quizTelemetry.innerHTML = `
        <span class="studio-badge">${tel.question_count || 0} câu hỏi</span>
        <span class="studio-badge">${tel.unique_sections_covered || 0} mục phủ</span>
        <span class="studio-badge">${tel.latency_ms || 0} ms</span>
        <div class="studio-prov-line">${esc((tel.provenance?.neural || []).join(" • ") || "Extractive Span-Grounded")}</div>
      `;
    }

    const qs = data.questions || [];
    if (!qs.length) {
      stopExamTimer();
      quizOutput.innerHTML = `<div class="studio-empty">${esc(data.refused_reason || "Không đủ dữ kiện để tạo câu hỏi.")}</div>`;
      return;
    }

    if (data.mode === "exam" && data.time_limit_min) {
      startExamTimer(data.time_limit_min);
    } else {
      stopExamTimer();
    }

    const letters = ["A", "B", "C", "D"];
    const html =
      qs
        .map(
          (q) => `
        <div class="quiz-card" data-qid="${esc(q.id)}">
          <div class="quiz-card-head">
            <span class="quiz-num">Câu ${q.index}</span>
            <span class="studio-badge ${q.difficulty === "hard" ? "danger" : q.difficulty === "medium" ? "warn" : "ok"}">${esc(q.type === "true_false" ? "Đúng/Sai" : q.difficulty.toUpperCase())}</span>
            <span class="quiz-cit-tag" title="${esc(q.citation.doc_name)}">${esc(q.citation.section)}</span>
          </div>
          <div class="quiz-stem">${renderStudioMd(q.question)}</div>
          <div class="quiz-opts">
            ${q.options
              .map(
                (opt, idx) => `
              <label class="quiz-opt">
                <input type="radio" name="qz_${esc(q.id)}" value="${idx}" />
                <span class="quiz-opt-letter">${letters[idx] || idx + 1}.</span>
                <span>${esc(opt)}</span>
              </label>
            `
              )
              .join("")}
          </div>
          <div class="quiz-feedback hidden"></div>
        </div>
      `
        )
        .join("") +
      `<div class="quiz-submit-row">
        <button id="studioQuizGradeBtn" type="button" class="mini-action-btn primary" style="width:100%;padding:8px 12px;font-size:13px;">Chấm điểm &amp; Chẩn đoán mục yếu</button>
      </div>
      <div id="studioQuizResultBox" class="quiz-result-box hidden"></div>`;

    quizOutput.innerHTML = html;
    quizOutput.querySelectorAll('input[type="radio"]').forEach((inp) => {
      inp.addEventListener("change", () => {
        const qid = inp.name.replace(/^qz_/, "");
        studioState.userAnswers[qid] = Number(inp.value);
      });
    });
    const gradeBtn = $id("studioQuizGradeBtn");
    if (gradeBtn) gradeBtn.addEventListener("click", submitQuizGrade);
  }

  async function submitQuizGrade() {
    if (!studioState.lastQuiz || !studioState.lastQuiz.questions?.length) return;
    stopExamTimer();
    const res = await fetch("/api/studio/exam/grade", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        questions: studioState.lastQuiz.questions,
        user_answers: studioState.userAnswers,
      }),
    });
    const graded = await res.json();
    if (!res.ok) return;

    (graded.per_question || []).forEach((pq) => {
      const card = quizOutput.querySelector(`.quiz-card[data-qid="${CSS.escape(pq.id)}"]`);
      if (!card) return;
      card.classList.remove("is-correct", "is-wrong");
      card.classList.add(pq.is_correct ? "is-correct" : "is-wrong");
      const fb = card.querySelector(".quiz-feedback");
      if (fb) {
        fb.classList.remove("hidden");
        fb.innerHTML = `<strong>${pq.is_correct ? "✓ Chính xác" : `✗ Chưa đúng (Đáp án: ${esc(pq.correct_answer)})`}</strong><br/>${renderStudioMd(pq.explanation)}`;
      }
    });

    const box = $id("studioQuizResultBox");
    if (box) {
      box.classList.remove("hidden");
      const weakHtml = (graded.weak_sections || []).length
        ? `<div class="quiz-weak-list">
            <div class="quiz-weak-title">Chẩn đoán lỗ hổng kiến thức (SA-CMS):</div>
            ${graded.weak_sections
              .map(
                (w) => `<div class="quiz-weak-item">
                  <span>${esc(w.recommendation)}</span>
                  <button type="button" class="mini-action-btn quiz-review-btn" data-sec="${esc(w.section)}">Ôn ngay</button>
                </div>`
              )
              .join("")}
          </div>`
        : `<div class="quiz-weak-ok">Tuyệt vời! Không phát hiện mục nào có tỷ lệ sai ≥ 50%.</div>`;
      box.innerHTML = `
        <div class="quiz-score-head">Kết quả: <b>${graded.correct}/${graded.total}</b> (${graded.score_pct}% • <b>${graded.score_10}/10</b>)</div>
        ${weakHtml}
      `;
      box.querySelectorAll(".quiz-review-btn").forEach((b) => {
        b.addEventListener("click", () => {
          const sec = b.getAttribute("data-sec");
          if (sec && typeof hooks().sendPrompt === "function") {
            hooks().sendPrompt(`Tóm tắt kiến thức trọng tâm và số liệu cần nhớ của mục "${sec}"?`);
          }
        });
      });
    }
  }

  function renderMultiDocQA(data) {
    studioState.lastQuiz = { mode: "multidoc_qa", export_markdown: data.export_markdown, questions: [] };
    stopExamTimer();
    if (quizExportBtn) quizExportBtn.disabled = !data.export_markdown;
    const tel = data.telemetry || {};
    if (quizTelemetry) {
      quizTelemetry.innerHTML = `
        <span class="studio-badge">${tel.question_count || 0} câu hỏi &amp; lời giải</span>
        <span class="studio-badge ok">${tel.cross_doc_count || 0} câu đối chiếu đa TL</span>
        <span class="studio-badge">${data.doc_count || 0} tài liệu</span>
        <span class="studio-badge">${tel.latency_ms || 0} ms</span>
        <div class="studio-prov-line">${esc((tel.heads_used || []).join(" • ") || "SA-CMS + Head 1/3/5/6")}</div>
      `;
    }

    const items = data.qa_items || [];
    if (!items.length) {
      quizOutput.innerHTML = `<div class="studio-empty">Chưa đủ dữ kiện để sinh bộ câu hỏi &amp; giải đáp.</div>`;
      return;
    }

    const typeMeta = {
      cross_doc_compare: { cls: "danger", label: "So sánh đa TL" },
      cross_doc_unique: { cls: "warn", label: "Riêng từng TL" },
      fact_kpi: { cls: "ok", label: "Số liệu / KPI" },
      section_synthesis: { cls: "", label: "Tổng hợp mục" },
    };

    quizOutput.innerHTML = items
      .map((it) => {
        const tm = typeMeta[it.type] || typeMeta.section_synthesis;
        const citsHtml = (it.citations || [])
          .map((c) => `<span class="mm-kpi-chip">${esc(c.doc_name)} • ${esc(c.section)}</span>`)
          .join("");
        return `
          <details class="quiz-card" open>
            <summary class="quiz-card-head" style="cursor:pointer;list-style:none;">
              <span class="quiz-num">Câu ${it.index}</span>
              <span class="studio-badge ${tm.cls}">${tm.label}</span>
              <div style="width:100%;font-size:12px;font-weight:600;color:var(--text-primary);margin-top:4px;">${esc(it.question)}</div>
            </summary>
            <div class="quiz-feedback" style="margin-top:8px;">
              ${renderStudioMd(it.answer)}
              <div class="mm-kpi-row" style="margin-top:6px;">${citsHtml}</div>
              <div style="margin-top:6px;">
                <button type="button" class="mini-action-btn qa-ask-more-btn" data-q="${esc(it.question)}">Hỏi sâu ở khung Chat</button>
              </div>
            </div>
          </details>
        `;
      })
      .join("");

    quizOutput.querySelectorAll(".qa-ask-more-btn").forEach((b) => {
      b.addEventListener("click", () => {
        const q = b.getAttribute("data-q");
        if (q && typeof hooks().sendPrompt === "function") hooks().sendPrompt(q);
      });
    });
  }

  async function runQuiz() {
    const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
    const activeIds = (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
    if (!activeIds.length) {
      toast("Hãy bật ít nhất 1 tài liệu ở cột trái trước khi tạo câu hỏi.");
      return;
    }
    const modeVal = (quizModeSelect && quizModeSelect.value) || "quiz";
    const numQ = Number((quizCountSelect && quizCountSelect.value) || 8);
    quizRunBtn.disabled = true;
    quizOutput.innerHTML = `<div class="studio-loading">${
      modeVal === "multidoc_qa"
        ? "Đang sinh bộ câu hỏi & giải đáp đa tài liệu (SA-CMS + Head 1/3/5/6)..."
        : "Đang sinh câu hỏi bám nguyên văn (Head 3 + Head 5 + Head 1 Distractors)..."
    }</div>`;
    try {
      const endpoint = modeVal === "multidoc_qa" ? "/api/studio/multidoc-qa" : "/api/studio/quiz";
      const payload =
        modeVal === "multidoc_qa"
          ? { doc_ids: activeIds, num_questions: numQ, include_cross_doc: true }
          : { doc_ids: activeIds, mode: modeVal, num_questions: numQ, include_true_false: true, seed: Math.floor(Date.now() % 10000) };
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi tạo câu hỏi");
      if (modeVal === "multidoc_qa") {
        renderMultiDocQA(data);
      } else {
        renderQuiz(data);
      }
    } catch (err) {
      quizOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    } finally {
      quizRunBtn.disabled = false;
    }
  }

  if (quizRunBtn) quizRunBtn.addEventListener("click", runQuiz);
  if (quizExportBtn) {
    quizExportBtn.addEventListener("click", () => {
      if (!studioState.lastQuiz?.export_markdown) return;
      const blob = new Blob([studioState.lastQuiz.export_markdown], { type: "text/markdown;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `struct_hope_${studioState.lastQuiz.mode || "quiz"}.md`;
      a.click();
      URL.revokeObjectURL(a.href);
      toast("Đã tải xuống đề kiểm tra (.md)");
    });
  }

  // ========================================================================
  // 4. Grounded Chat-Session Summarizer (Head 3 + Head 5 + Head 1 MMR)
  // ========================================================================
  function renderChatSummary(data) {
    studioState.lastSummary = data;
    if (sumCopyBtn) sumCopyBtn.disabled = !data.export_markdown;
    const tel = data.telemetry || {};
    if (sumTelemetry) {
      sumTelemetry.innerHTML = `
        <span class="studio-badge">${data.answered_count || 0}/${data.turn_count || 0} lượt có nguồn</span>
        <span class="studio-badge">Nén ${tel.compression_ratio || 0}×</span>
        <span class="studio-badge">${tel.latency_ms || 0} ms</span>
        <div class="studio-prov-line">${esc((tel.provenance?.neural || []).join(" • "))}</div>
      `;
    }

    if (!data.turn_count) {
      sumOutput.innerHTML = `<div class="studio-empty">Hãy hỏi ít nhất 1 câu ở khung Chat giữa rồi bấm "Tóm tắt phiên Chat".</div>`;
      return;
    }

    const groupsHtml = (data.topic_groups || [])
      .map(
        (g) => `
        <div class="sum-group">
          <div class="sum-group-title">${esc(g.topic)}</div>
          <ul>
            ${(g.facts || [])
              .map(
                (f) => `<li>${renderStudioMd(f.text)} ${f.badge ? `<span class="mm-kpi-chip">${esc(f.badge)}</span>` : ""}</li>`
              )
              .join("")}
          </ul>
        </div>
      `
      )
      .join("");

    const gapsHtml = (data.unanswered_gaps || []).length
      ? `<div class="sum-gap-box">
          <div class="sum-group-title">Câu hỏi chưa có trong tài liệu (${data.unanswered_gaps.length})</div>
          <ul>${data.unanswered_gaps.map((g) => `<li>${esc(g.query)}</li>`).join("")}</ul>
        </div>`
      : "";

    const sugHtml = (data.suggested_sections || []).length
      ? `<div class="sum-sug-box">
          <div class="sum-group-title">Mục liên quan chưa đọc (Gợi ý ôn tiếp)</div>
          <div class="sum-sug-list">
            ${data.suggested_sections
              .map(
                (s) => `<button type="button" class="sum-sug-chip" data-q="${esc(s.suggested_query)}">+ ${esc(s.section)}</button>`
              )
              .join("")}
          </div>
        </div>`
      : "";

    sumOutput.innerHTML = groupsHtml + gapsHtml + sugHtml;
    sumOutput.querySelectorAll(".sum-sug-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.getAttribute("data-q");
        if (q && typeof hooks().sendPrompt === "function") hooks().sendPrompt(q);
      });
    });
  }

  async function runChatSummary() {
    const st = typeof hooks().getState === "function" ? hooks().getState() : {};
    const sess = typeof hooks().getActiveSession === "function" ? hooks().getActiveSession() : null;
    const activeIds = (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
    if (sumRunBtn) sumRunBtn.disabled = true;
    sumOutput.innerHTML = `<div class="studio-loading">Đang tổng hợp ghi chú ôn tập (Head 3 + Head 5 + MMR)...</div>`;
    try {
      const res = await fetch("/api/studio/chat-summary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          conversation_id: (sess && sess.id) || "default",
          messages: (sess && sess.messages) || [],
          active_doc_ids: activeIds,
          max_bullets: 10,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi tóm tắt phiên chat");
      renderChatSummary(data);
    } catch (err) {
      sumOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    } finally {
      if (sumRunBtn) sumRunBtn.disabled = false;
    }
  }

  async function runMultiDocSummary() {
    const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
    const activeIds = (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
    if (!activeIds.length) {
      toast("Hãy bật ít nhất 1 tài liệu ở cột trái trước khi tóm tắt.");
      return;
    }
    if (multiDocSumBtn) multiDocSumBtn.disabled = true;
    sumOutput.innerHTML = `<div class="studio-loading">Đang tổng hợp & tóm tắt ${activeIds.length} tài liệu (SA-CMS + Head 1/3/5/6)...</div>`;
    try {
      const res = await fetch("/api/studio/multidoc-summary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_ids: activeIds, bullets_per_doc: 4 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi tóm tắt đa tài liệu");
      studioState.lastSummary = { export_markdown: data.answer };
      if (sumCopyBtn) sumCopyBtn.disabled = !data.answer;
      const tel = data.telemetry || {};
      if (sumTelemetry) {
        sumTelemetry.innerHTML = `
          <span class="studio-badge ok">${data.doc_count || 0} tài liệu phủ 100%</span>
          <span class="studio-badge">${tel.latency_ms || 0} ms</span>
          <div class="studio-prov-line">${esc((tel.heads_used || []).join(" • "))}</div>
        `;
      }
      const docsHtml = (data.per_doc_summaries || [])
        .map(
          (ds) => `
          <div class="sum-group">
            <div class="sum-group-title">${esc(ds.doc_name)}</div>
            <ul>${(ds.bullets || [])
              .map((b) => `<li><b>${esc(b.section)}</b>: ${renderStudioMd(b.text)} ${b.badge ? `<span class="mm-kpi-chip">${esc(b.badge)}</span>` : ""}</li>`)
              .join("")}</ul>
          </div>
        `
        )
        .join("");
      const cross = data.cross_doc || {};
      const crossItems = [
        ...(cross.conflicts || []).map((c) => `<li><b>[Khác biệt]</b> ${renderStudioMd(c)}</li>`),
        ...(cross.shared || []).map((s) => `<li><b>[Chung]</b> ${renderStudioMd(s)}</li>`),
        ...(cross.unique_notes || []).map((u) => `<li><b>[Riêng]</b> ${renderStudioMd(u)}</li>`),
      ];
      const crossHtml = crossItems.length
        ? `<div class="sum-gap-box"><div class="sum-group-title">Đối chiếu chéo giữa các tài liệu</div><ul>${crossItems.join("")}</ul></div>`
        : "";
      sumOutput.innerHTML = docsHtml + crossHtml;
    } catch (err) {
      sumOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    } finally {
      if (multiDocSumBtn) multiDocSumBtn.disabled = false;
    }
  }

  if (sumRunBtn) sumRunBtn.addEventListener("click", runChatSummary);
  if (multiDocSumBtn) multiDocSumBtn.addEventListener("click", runMultiDocSummary);
  if (sumCopyBtn) {
    sumCopyBtn.addEventListener("click", () => {
      if (studioState.lastSummary?.export_markdown) {
        navigator.clipboard?.writeText(studioState.lastSummary.export_markdown);
        toast("Đã sao chép ghi chú ôn tập (Markdown)");
      }
    });
  }

  // ========================================================================
  // 5. Dashboard: Baseline vs Group Algorithm Map & Live Ablation Proof
  // ========================================================================
  async function loadDashboardAlgorithmMap(force = false) {
    if (studioState.algoMapLoaded && !force) return;
    if (!algoLayersHost) return;
    algoLayersHost.innerHTML = `<div class="studio-loading">Đang tải bản đồ thuật toán & dữ liệu ablation thật...</div>`;
    try {
      const res = await fetch("/api/benchmark/algorithm-map", { cache: "no-store" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không tải được bản đồ thuật toán");
      studioState.algoMapLoaded = true;

      // 1. Render 6-layer Baseline vs Group Improvement comparison table
      const rows = (data.layers || [])
        .map(
          (l) => `
          <tr>
            <td>
              <div class="algo-layer-name">${esc(l.layer)}</div>
              <span class="algo-prov-badge tag-${esc(l.provenance_tag)}">${esc(l.provenance_label)}</span>
            </td>
            <td>
              <ul class="algo-bullet-list base">${(l.baseline_algorithms || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
            </td>
            <td>
              <ul class="algo-bullet-list imp">${(l.group_improvements || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
            </td>
            <td>
              <div class="algo-why-text">${esc(l.why_better)}</div>
              <span class="algo-metric-pill">${esc(l.metric_badge)}</span>
            </td>
          </tr>
        `
        )
        .join("");
      algoLayersHost.innerHTML = `
        <div class="bench-table-scroll">
          <table class="bench-table algo-map-table">
            <thead>
              <tr>
                <th style="width:18%;">Tầng &amp; Nguồn gốc</th>
                <th style="width:24%;">Thuật toán Mô hình Gốc (Baseline)</th>
                <th style="width:31%;">Nhóm thêm / Cải tiến ở đúng chỗ nào</th>
                <th style="width:27%;">Tại sao tốt hơn? (Số liệu đo thật)</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;

      // 2. Render Head-by-Head Ablation Proof (H1–H6) from results/head_ablation_v4.json
      if (algoAblationHost) {
        const abl = data.head_ablation_v4 || [];
        if (abl.length) {
          algoAblationHost.innerHTML = `
            <div class="bench-table-scroll">
              <table class="bench-table">
                <thead>
                  <tr>
                    <th>Biến thể (Cắt đúng 1 thành phần)</th>
                    <th>Pass Rate</th>
                    <th>Strict Binary</th>
                    <th>Recall@5</th>
                    <th>Rò rỉ chéo (Leak)</th>
                    <th>Token F1</th>
                  </tr>
                </thead>
                <tbody>
                  ${abl
                    .map(
                      (r, idx) => `<tr class="${idx === 0 ? "algo-row-full" : ""}">
                        <td><strong>${esc(r.variant)}</strong></td>
                        <td>${r.pass_rate_pct.toFixed(2)}%</td>
                        <td>${r.strict_binary_pct.toFixed(2)}%</td>
                        <td>${r.recall_at_5_pct.toFixed(2)}%</td>
                        <td class="${r.leakage_pct > 0 ? "algo-leak-bad" : ""}">${r.leakage_pct.toFixed(2)}%</td>
                        <td>${r.token_f1.toFixed(4)}</td>
                      </tr>`
                    )
                    .join("")}
                </tbody>
              </table>
            </div>
          `;
        } else {
          algoAblationHost.innerHTML = `<div class="studio-empty">Chưa có tệp <code>results/head_ablation_v4.json</code>.</div>`;
        }
      }

      // 3. Render Study Studio NCKH Evaluation Matrix (results/notebooklm_eval_matrix.json)
      if (algoStudioEvalHost) {
        const sm = data.studio_eval_matrix;
        if (sm && Array.isArray(sm.tasks) && sm.tasks.length) {
          algoStudioEvalHost.innerHTML = `
            <div class="bench-table-scroll">
              <table class="bench-table">
                <thead>
                  <tr>
                    <th>Bài toán Study Studio</th>
                    <th>Quy mô (N)</th>
                    <th>Baseline (Thuật toán cơ sở)</th>
                    <th>Proposed (Struct-HOPE + Heads)</th>
                    <th>Δ &amp; Kiểm định (p / 95% CI)</th>
                    <th>p95 (ms)</th>
                  </tr>
                </thead>
                <tbody>
                  ${sm.tasks
                    .map(
                      (t) => `<tr>
                        <td><strong>${esc(t.task_name)}</strong><div class="algo-sub-note">${esc(t.metric_name)}</div></td>
                        <td>${esc(t.n_samples)}</td>
                        <td>${esc(t.baseline_display)}</td>
                        <td><strong>${esc(t.proposed_display)}</strong></td>
                        <td><span class="algo-metric-pill">${esc(t.delta_display)}</span><div class="algo-sub-note">${esc(t.sig_display || "")}</div></td>
                        <td>${esc(t.p95_ms)} ms</td>
                      </tr>`
                    )
                    .join("")}
                </tbody>
              </table>
            </div>
          `;
        } else {
          algoStudioEvalHost.innerHTML = `<div class="studio-empty">Chưa chạy thực nghiệm <code>scripts/eval_study_studio_v6.py</code> — sau khi chạy sẽ tự động hiển thị bảng đối chứng có kiểm định thống kê tại đây.</div>`;
        }
      }
    } catch (err) {
      algoLayersHost.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    }
  }

  if (algoRefreshBtn) {
    algoRefreshBtn.addEventListener("click", () => loadDashboardAlgorithmMap(true));
  }

  // Expose Studio API to app.js
  window._hopeStudyStudio = {
    syncStudioDocs,
    focusSingleDocument,
    setStudioOpen,
    setStudioTab,
    loadDashboardAlgorithmMap,
    getFocusDocId: () => studioState.focusDocId,
  };

  // Initial sync once app.js hydrates documents
  setTimeout(syncStudioDocs, 600);
})();
