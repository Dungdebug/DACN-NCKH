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
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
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
    open: typeof window !== "undefined" ? window.innerWidth > 900 : true,
    activeTab: "mindmap", // "mindmap" | "compare" | "quiz" | "summary" | "source" | "notes"
    activeNotebookId: localStorage.getItem("hope_active_notebook_id") || "default",
    notebooks: [],
    focusDocId: null,
    preFocusDocIds: null,
    lastMindmap: null,
    lastCompare: null,
    lastQuiz: null,
    userAnswers: {},
    examTimerId: null,
    examSecondsLeft: 0,
    lastSummary: null,
    lastAudioScript: null,
    lastSourceContext: null,
    lastBriefingKey: "",
    briefingTimerId: null,
    algoMapLoaded: false,
  };

  // Multi-Notebook, Briefing, Source Highlight, Notes & Audio refs (v7.0)
  const nbSelect = $id("notebookSelect");
  const newNbBtn = $id("newNotebookBtn");
  const saveNbDocsBtn = $id("saveNotebookDocsBtn");
  const delNbBtn = $id("delNotebookBtn");
  const briefingBadge = $id("briefingNotebookBadge");
  const briefingTitle = $id("briefingNotebookTitle");
  const briefingMeta = $id("briefingNotebookMeta");
  const briefingBulletsHost = $id("briefingBulletsHost");
  const dynamicStarterGrid = $id("dynamicStarterGrid");
  const briefingRefreshBtn = $id("briefingRefreshBtn");
  const briefingMindmapBtn = $id("briefingMindmapBtn");
  const briefingQuizBtn = $id("briefingQuizBtn");
  const briefingAudioBtn = $id("briefingAudioBtn");
  const sumPinBtn = $id("studioSummaryPinBtn");
  const audioRunBtn = $id("studioAudioRunBtn");
  const audioPlayerBar = $id("studioAudioPlayerBar");
  const audioStatus = $id("studioAudioStatus");
  const audioPlayBtn = $id("studioAudioPlayBtn");
  const audioStopBtn = $id("studioAudioStopBtn");
  const audioDownloadBtn = $id("studioAudioDownloadBtn");
  const srcMeta = $id("sourceViewerMeta");
  const srcActions = $id("sourceViewerActions");
  const srcPinBtn = $id("sourceViewerPinBtn");
  const srcAskBtn = $id("sourceViewerAskBtn");
  const srcOutput = $id("sourceViewerOutput");
  const noteTitleInput = $id("personalNoteTitle");
  const noteBodyInput = $id("personalNoteBody");
  const addNoteBtn = $id("addPersonalNoteBtn");
  const notesTelemetry = $id("studioNotesTelemetry");
  const notesOutput = $id("studioNotesOutput");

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

  // v9.5 Zero-LLM Studio Artifacts refs (Flashcards, Slides, KPI Infographic SVG)
  const fcRunBtn = $id("studioFlashcardsRunBtn");
  const fcProgress = $id("studioFlashcardsProgress");
  const fcTelemetry = $id("studioFlashcardsTelemetry");
  const fcOutput = $id("studioFlashcardsOutput");
  const slRunBtn = $id("studioSlidesRunBtn");
  const slPrintBtn = $id("studioSlidesPrintBtn");
  const slTelemetry = $id("studioSlidesTelemetry");
  const slOutput = $id("studioSlidesOutput");
  const igRunBtn = $id("studioInfographicRunBtn");
  const igTelemetry = $id("studioInfographicTelemetry");
  const igOutput = $id("studioInfographicOutput");

  // Dashboard Algorithm Map refs
  const algoInventoryHost = $id("benchAlgoInventoryHost");
  const algoLayersHost = $id("benchAlgoLayersHost");
  const algoV8Host = $id("benchAlgoV8Host");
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
  setStudioOpen(studioState.open);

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

    const populate = (sel, preferredId, fallbackIdx, includeAllActive = false) => {
      if (!sel) return;
      const prev = sel.value;
      sel.innerHTML = "";
      if (includeAllActive && enabledDocs.length >= 2) {
        const optAll = document.createElement("option");
        optAll.value = "__active_all__";
        optAll.textContent = `✦ Tổng hợp ${enabledDocs.length} tài liệu đang bật`;
        sel.appendChild(optAll);
      }
      docs.forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.doc_id;
        opt.textContent = `${d.enabled ? "● " : "○ "}${d.name.split(" (")[0]} (${d.num_chunks} đoạn)`;
        sel.appendChild(opt);
      });
      if (includeAllActive && prev === "__active_all__" && enabledDocs.length >= 2) {
        sel.value = "__active_all__";
      } else if (preferredId && docs.some((d) => d.doc_id === preferredId)) {
        sel.value = preferredId;
      } else if (prev && docs.some((d) => d.doc_id === prev)) {
        sel.value = prev;
      } else if (includeAllActive && enabledDocs.length >= 2 && !studioState.focusDocId) {
        sel.value = "__active_all__";
      } else if (enabledDocs[fallbackIdx]) {
        sel.value = enabledDocs[fallbackIdx].doc_id;
      } else if (docs[fallbackIdx]) {
        sel.value = docs[fallbackIdx].doc_id;
      }
    };

    populate(mmDocSelect, studioState.focusDocId || (enabledDocs.length === 1 ? enabledDocs[0].doc_id : ""), 0, true);
    populate(cmpDocASelect, enabledDocs[0] && enabledDocs[0].doc_id, 0, false);
    populate(cmpDocBSelect, (enabledDocs[1] && enabledDocs[1].doc_id) || (docs[1] && docs[1].doc_id), Math.min(1, Math.max(0, docs.length - 1)), false);
    scheduleBriefingRefresh(false);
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
  // 1. Mindmap / Interactive NotebookLM SVG Graph (SA-CMS + H2 + H1 + MMR)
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

    mmOutput.innerHTML = "";
    const canvasHost = document.createElement("div");
    canvasHost.className = "studio-mm-canvas-host";
    mmOutput.appendChild(canvasHost);

    if (window.HopeMindmapCanvas && typeof window.HopeMindmapCanvas.mount === "function") {
      window.HopeMindmapCanvas.mount(canvasHost, data, {
        mode: "studio",
        height: 410,
        onNodeClick: (node, prompt) => {
          const scopedDocId = node && node.doc_id && node.doc_id !== "__multi__" ? node.doc_id : (data.doc_id !== "__multi__" ? data.doc_id : "");
          if (prompt && typeof hooks().sendPrompt === "function") {
            hooks().sendPrompt(prompt, scopedDocId ? { activeDocIds: [scopedDocId] } : {});
          }
        },
      });
    }

    const nodeMap = {};
    nodes.forEach((n) => {
      nodeMap[n.id] = n;
    });
    const semanticLinks = edges.filter((e) => e.kind === "semantic_link");
    if (semanticLinks.length) {
      const crossBox = document.createElement("div");
      crossBox.className = "mm-cross-box";
      crossBox.innerHTML = `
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
      `;
      mmOutput.appendChild(crossBox);
    }
  }

  async function runMindmap() {
    const docId = mmDocSelect && mmDocSelect.value;
    const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
    const enabledIds = (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
    if (!docId && !enabledIds.length) {
      toast("Hãy tải lên hoặc chọn 1 tài liệu trước.");
      return;
    }
    mmRunBtn.disabled = true;
    mmOutput.innerHTML = `<div class="studio-loading">Đang vẽ sơ đồ tư duy tương tác (SA-CMS + Head 2 + Head 1)...</div>`;
    try {
      let res;
      if (docId === "__active_all__" || (!docId && enabledIds.length >= 2)) {
        res = await fetch("/api/studio/mindmap/multi", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            doc_ids: enabledIds,
            notebook_id: studioState.activeNotebookId || "default",
            max_depth: 3,
          }),
        });
      } else {
        const targetId = docId || enabledIds[0];
        res = await fetch(`/api/studio/mindmap/${encodeURIComponent(targetId)}?max_depth=3&max_concepts=3`);
      }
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
    if (sumPinBtn) sumPinBtn.disabled = !data.export_markdown;
    if (audioPlayerBar) audioPlayerBar.classList.add("hidden");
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
      studioState.lastSummary = { export_markdown: data.answer, citations: data.citations || [], title: `Tóm tắt ${data.doc_count} tài liệu` };
      if (sumCopyBtn) sumCopyBtn.disabled = !data.answer;
      if (sumPinBtn) sumPinBtn.disabled = !data.answer;
      if (audioPlayerBar) audioPlayerBar.classList.add("hidden");
      const tel = data.telemetry || {};
      if (sumTelemetry) {
        const reqCnt = data.requested_doc_count || data.doc_count || 0;
        const covTxt = data.coverage_truncated
          ? `${data.doc_count || 0}/${reqCnt} tài liệu (giới hạn batch)`
          : `${data.doc_count || 0}/${reqCnt} tài liệu đã chọn`;
        sumTelemetry.innerHTML = `
          <span class="studio-badge ok">${covTxt}</span>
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

      // 0. Render Dedicated Algorithm Inventory & Exact Counts (Baseline vs Group Improved v8.0)
      if (algoInventoryHost && data.algorithm_inventory) {
        const inv = data.algorithm_inventory;
        const baseList = inv.baseline_algorithms || [];
        const neuralList = inv.improved_neural_algorithms || [];
        const sysList = inv.improved_system_algorithms || [];
        const auditBadge = data.zero_llm_verified
          ? `<span class="algo-metric-pill">AST Audit: PASS (0 LLM / 0 API ngoài)</span>`
          : `<span class="algo-prov-badge tag-group_studio">Zero-LLM Audit: ${esc(data.zero_llm_audit_status || "chưa quét")}</span>`;

        const renderItem = (it, badgeClass, badgeText) => `
          <div class="algo-inv-item">
            <div class="algo-inv-item-head">
              <span class="algo-inv-id">${esc(it.id)}</span>
              <strong class="algo-inv-name">${esc(it.name)}</strong>
              <span class="algo-prov-badge ${badgeClass}">${esc(badgeText)}</span>
            </div>
            <div class="algo-inv-role">${esc(it.role)}</div>
            <div class="algo-inv-file"><code>${esc(it.source_file)}</code></div>
          </div>
        `;

        algoInventoryHost.innerHTML = `
          <div class="algo-inv-kpis">
            <div class="algo-inv-kpi base">
              <div class="algo-inv-kpi-num">${esc(inv.baseline_count)}</div>
              <div class="algo-inv-kpi-lbl">Thuật toán Mô hình Gốc (Baseline)</div>
              <div class="algo-inv-kpi-sub">4 lõi bài báo HOPE + 3 cơ chế RAG phẳng</div>
            </div>
            <div class="algo-inv-kpi imp">
              <div class="algo-inv-kpi-num">${esc(inv.improved_total_count)}</div>
              <div class="algo-inv-kpi-lbl">Thuật toán Nhóm Cải tiến (v8.0)</div>
              <div class="algo-inv-kpi-sub">${esc(inv.improved_neural_count)} Neural GPU + ${esc(inv.improved_system_count)} IR / SA-CMS / Suy luận</div>
            </div>
            <div class="algo-inv-kpi neural">
              <div class="algo-inv-kpi-num">${esc(inv.improved_neural_count)}</div>
              <div class="algo-inv-kpi-lbl">Mạng Neural tự viết &amp; train GPU</div>
              <div class="algo-inv-kpi-sub">ST-CMS, Struct-DGD, VI50-SFT + 7 Heads (H1–H7)</div>
            </div>
            <div class="algo-inv-kpi sys">
              <div class="algo-inv-kpi-num">${esc(inv.improved_system_count)}</div>
              <div class="algo-inv-kpi-lbl">Thuật toán IR, SA-CMS &amp; Studio</div>
              <div class="algo-inv-kpi-sub">Hybrid RRF, FactGraph, 2-Hop, 3-Turn, Mindmap/Quiz</div>
            </div>
          </div>
          <div class="algo-inv-audit-row">${auditBadge}</div>
          <div class="algo-inv-grid">
            <div class="algo-inv-col">
              <h4 class="algo-inv-col-title base">A. Mô hình Gốc — Baseline (${baseList.length} thuật toán)</h4>
              <div class="algo-inv-list">
                ${baseList.map((it) => renderItem(it, "tag-paper_plus_group", it.group)).join("")}
              </div>
            </div>
            <div class="algo-inv-col">
              <h4 class="algo-inv-col-title imp">B. Nhóm Cải tiến v8.0 — Mạng Neural tự viết &amp; huấn luyện GPU (${neuralList.length} thuật toán)</h4>
              <div class="algo-inv-list">
                ${neuralList.map((it) => renderItem(it, "tag-group_neural", it.provenance)).join("")}
              </div>
              <h4 class="algo-inv-col-title sys" style="margin-top:16px;">C. Nhóm Cải tiến v8.0 — Truy hồi IR, SA-CMS, Suy luận &amp; Study Studio (${sysList.length} thuật toán)</h4>
              <div class="algo-inv-list">
                ${sysList.map((it) => renderItem(it, "tag-group_ir", it.provenance)).join("")}
              </div>
            </div>
          </div>
        `;
      }

      // 1. Render 7-layer Baseline vs Group Improvement comparison table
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

      // 2. Render Live Grounded-v8 (240q / 16 Unseen Docs) Strict Ablation Table
      if (algoV8Host) {
        const gv8 = data.grounded_v8_ablation;
        if (gv8 && Array.isArray(gv8.variants) && gv8.variants.length) {
          const comps = gv8.comparisons_vs_full || [];
          algoV8Host.innerHTML = `
            <div class="bench-table-scroll">
              <table class="bench-table">
                <thead>
                  <tr>
                    <th>Biến thể (Grounded-v8 • ${esc(gv8.n_items)}q mù)</th>
                    <th>Strict Pass</th>
                    <th>Full FR</th>
                    <th>Binary Acc</th>
                    <th>Refusal P/R (F1)</th>
                    <th>H5 Raw (Ovr)</th>
                    <th>H6 Dec (Corr)</th>
                    <th>p50 / p95</th>
                  </tr>
                </thead>
                <tbody>
                  ${gv8.variants
                    .map((r) => {
                      const ht = r.honest_telemetry || {};
                      return `<tr class="${r.id === "full" ? "algo-row-full" : ""}">
                        <td><strong>${esc(r.label)}</strong></td>
                        <td><strong>${(Number(r.strict_pass_rate || 0) * 100).toFixed(2)}%</strong></td>
                        <td>${(Number(r.full_fact_recall || 0) * 100).toFixed(1)}%</td>
                        <td>${(Number(r.binary_accuracy || 0) * 100).toFixed(1)}%</td>
                        <td>${(Number(r.refusal_precision || 0) * 100).toFixed(1)} / ${(Number(r.refusal_recall || 0) * 100).toFixed(1)}% (${(Number(r.refusal_f1 || 0) * 100).toFixed(1)}%)</td>
                        <td>${esc(ht.h5_raw_accepted || 0)}/${esc(ht.h5_attempted || 0)} (${esc(ht.h5_rule_overridden || 0)})</td>
                        <td>${esc(ht.h6_decided || 0)}/${esc(ht.h6_attempted || 0)} (${esc(ht.h6_corroborated || 0)})</td>
                        <td>${Number(r.latency_p50_ms || 0).toFixed(0)} / ${Number(r.latency_p95_ms || 0).toFixed(0)} ms</td>
                      </tr>`;
                    })
                    .join("")}
                </tbody>
              </table>
            </div>
            ${
              comps.length
                ? `<div class="algo-sub-note" style="margin-top:8px;">` +
                  comps
                    .map(
                      (c) =>
                        `<strong>Full vs ${esc(c.vs)}:</strong> ${Number(c.delta_pass_pp) >= 0 ? "+" : ""}${Number(c.delta_pass_pp).toFixed(2)} pp (95% CI [${c.bootstrap_95ci_pp[0]}, ${c.bootstrap_95ci_pp[1]}], p_holm=${c.p_holm})`
                    )
                    .join(" • ") +
                  `</div>`
                : ""
            }
          `;
        } else {
          algoV8Host.innerHTML = `<div class="studio-empty">Đang huấn luyện/chạy kiểm chứng <code>scripts/eval_grounded_v8.py</code> — sau khi hoàn tất sẽ tự động hiển thị bảng đối chứng thật 240 câu tại đây.</div>`;
        }
      }

      // 3. Render Head-by-Head Ablation Proof (H1–H6) from results/head_ablation_v4.json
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

  // ========================================================================
  // 6. NotebookLM v7.0: Multi-Notebook, Source Highlight, Briefing, Notes & Audio
  // ========================================================================
  function getActiveNotebookObj() {
    return (
      studioState.notebooks.find((n) => n.notebook_id === studioState.activeNotebookId) ||
      studioState.notebooks[0] || { notebook_id: "default", title: "Sổ tay mặc định", is_default: true, doc_ids: [] }
    );
  }

  async function loadNotebooks(applyScope = false) {
    try {
      const res = await fetch("/api/notebooks", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      studioState.notebooks = data.notebooks || [];
      if (!studioState.notebooks.some((n) => n.notebook_id === studioState.activeNotebookId)) {
        studioState.activeNotebookId = (studioState.notebooks[0] && studioState.notebooks[0].notebook_id) || "default";
      }
      localStorage.setItem("hope_active_notebook_id", studioState.activeNotebookId);
      renderNotebookSelect();
      const cur = getActiveNotebookObj();
      if (applyScope && !cur.is_default && Array.isArray(cur.doc_ids)) {
        await fetch("/api/documents/batch-toggle", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: "ids", doc_ids: cur.doc_ids }),
        });
        if (typeof hooks().fetchHealthAndDocs === "function") {
          await hooks().fetchHealthAndDocs();
        }
      }
      await loadNotes();
      scheduleBriefingRefresh(false);
    } catch (_) {}
  }

  function renderNotebookSelect() {
    if (!nbSelect) return;
    nbSelect.innerHTML = "";
    studioState.notebooks.forEach((n) => {
      const opt = document.createElement("option");
      opt.value = n.notebook_id;
      const docTag = n.is_default ? "Tất cả" : `${(n.doc_ids || []).length} TL`;
      opt.textContent = `${n.title} (${docTag} • ${n.note_count || 0} ghi chú)`;
      nbSelect.appendChild(opt);
    });
    nbSelect.value = studioState.activeNotebookId;
    const cur = getActiveNotebookObj();
    if (delNbBtn) delNbBtn.disabled = Boolean(cur.is_default);
    if (briefingTitle) briefingTitle.textContent = cur.title || "Sổ tay mặc định";
  }

  async function switchNotebook(nbId) {
    studioState.activeNotebookId = nbId || "default";
    studioState.focusDocId = null;
    studioState.preFocusDocIds = null;
    localStorage.setItem("hope_active_notebook_id", studioState.activeNotebookId);
    renderNotebookSelect();
    const cur = getActiveNotebookObj();
    if (!cur.is_default && Array.isArray(cur.doc_ids)) {
      await fetch("/api/documents/batch-toggle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "ids", doc_ids: cur.doc_ids }),
      });
      if (typeof hooks().fetchHealthAndDocs === "function") {
        await hooks().fetchHealthAndDocs();
      }
    }
    if (typeof hooks().onNotebookSwitched === "function") {
      hooks().onNotebookSwitched(studioState.activeNotebookId);
    }
    await loadNotes();
    loadNotebookBriefing(false);
    toast(`Đã chuyển sang sổ tay: ${cur.title}`);
  }

  if (nbSelect) {
    nbSelect.addEventListener("change", () => switchNotebook(nbSelect.value));
  }
  if (newNbBtn) {
    newNbBtn.addEventListener("click", async () => {
      const title = window.prompt("Tên sổ tay học tập mới (VD: Quy chế 2024-2026, Đồ án Mạng):");
      if (!title || !title.trim()) return;
      const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
      const enabledIds = (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
      const res = await fetch("/api/notebooks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: title.trim(), doc_ids: enabledIds }),
      });
      const data = await res.json();
      if (!res.ok) {
        toast(data.detail || "Không tạo được sổ tay mới");
        return;
      }
      studioState.activeNotebookId = data.notebook.notebook_id;
      await loadNotebooks(false);
      if (typeof hooks().onNotebookSwitched === "function") {
        hooks().onNotebookSwitched(studioState.activeNotebookId);
      }
      toast(`Đã tạo sổ tay "${data.notebook.title}" (${enabledIds.length} tài liệu)`);
    });
  }
  if (saveNbDocsBtn) {
    saveNbDocsBtn.addEventListener("click", async () => {
      const cur = getActiveNotebookObj();
      const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
      const enabledIds = (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
      const res = await fetch(`/api/notebooks/${encodeURIComponent(cur.notebook_id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_ids: enabledIds }),
      });
      if (res.ok) {
        await loadNotebooks(false);
        toast(`Đã lưu ${enabledIds.length} tài liệu vào "${cur.title}"`);
      }
    });
  }
  if (delNbBtn) {
    delNbBtn.addEventListener("click", async () => {
      const cur = getActiveNotebookObj();
      if (cur.is_default) return;
      if (!window.confirm(`Xóa sổ tay "${cur.title}" và toàn bộ ghi chú bên trong?`)) return;
      const res = await fetch(`/api/notebooks/${encodeURIComponent(cur.notebook_id)}`, { method: "DELETE" });
      if (res.ok) {
        studioState.activeNotebookId = "default";
        await loadNotebooks(false);
        if (typeof hooks().onNotebookSwitched === "function") {
          hooks().onNotebookSwitched("default");
        }
        toast(`Đã xóa sổ tay "${cur.title}"`);
      }
    });
  }

  // --- Auto Notebook Briefing & Dynamic Verified Starter Questions ---
  function scheduleBriefingRefresh(force = false) {
    if (studioState.briefingTimerId) clearTimeout(studioState.briefingTimerId);
    studioState.briefingTimerId = setTimeout(() => loadNotebookBriefing(force), 220);
  }

  async function loadNotebookBriefing(force = false) {
    if (!briefingBulletsHost || !dynamicStarterGrid) return;
    const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
    const activeIds = (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
    const key = `${studioState.activeNotebookId}::${activeIds.slice().sort().join(",")}`;
    if (!force && studioState.lastBriefingKey === key) return;
    studioState.lastBriefingKey = key;

    const cur = getActiveNotebookObj();
    if (briefingTitle) briefingTitle.textContent = cur.title || "Sổ tay mặc định";
    if (briefingBadge) briefingBadge.textContent = `Struct-HOPE NotebookLM Offline • ${activeIds.length} nguồn đang bật`;
    briefingBulletsHost.innerHTML = `<div class="studio-loading">Đang sinh tổng quan &amp; câu hỏi gợi ý từ ${activeIds.length} tài liệu...</div>`;

    try {
      const res = await fetch(`/api/notebooks/${encodeURIComponent(cur.notebook_id)}/briefing`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_ids: activeIds, force_refresh: force }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi tạo tổng quan sổ tay");

      if (briefingMeta) {
        briefingMeta.textContent =
          data.doc_count > 0
            ? `${data.doc_count}/${data.requested_doc_count || data.doc_count} nguồn đã tổng hợp • ${data.total_sections || 0} mục cấu trúc SA-CMS • 100% trích xuất có nguồn (${data.telemetry?.latency_ms || 0} ms)`
            : data.empty_message || "Chưa có tài liệu nào đang bật.";
      }

      const citsByIdx = {};
      (data.citations || []).forEach((c) => {
        citsByIdx[c.index] = c;
      });

      const bullets = data.overview_bullets || [];
      if (!bullets.length) {
        briefingBulletsHost.innerHTML = `<div class="studio-empty">${esc(data.empty_message || "Bật ít nhất 1 tài liệu ở cột trái để xem tổng quan.")}</div>`;
      } else {
        briefingBulletsHost.innerHTML = `<ul class="briefing-ul">${bullets
          .map(
            (b) => `<li>
              <b>${esc(b.doc_name)}</b> (${esc(b.section)}): ${renderStudioMd(b.text)}
              ${b.badge ? `<span class="mm-kpi-chip">${esc(b.badge)}</span>` : ""}
              <button type="button" class="briefing-cit-btn" data-cit-idx="${esc(b.cit_index)}">[${esc(b.cit_index)}]</button>
            </li>`
          )
          .join("")}</ul>`;
        briefingBulletsHost.querySelectorAll(".briefing-cit-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const cit = citsByIdx[Number(btn.getAttribute("data-cit-idx"))];
            if (cit) openSourceViewer(cit);
          });
        });
      }

      const starters = data.starter_questions || [];
      if (!starters.length) {
        dynamicStarterGrid.innerHTML = `<div class="studio-empty" style="grid-column:1/-1;">Tải lên hoặc bật tài liệu để tự sinh câu hỏi gợi ý bám đúng nội dung.</div>`;
      } else {
        dynamicStarterGrid.innerHTML = starters
          .map(
            (sq) => `
            <button class="suggestion-card" type="button" data-prompt="${esc(sq.question)}">
              <div class="sug-body">
                <div class="sug-title">${esc(sq.type === "cross_doc_compare" ? "Đối chiếu đa tài liệu" : sq.type === "fact_kpi" ? "Số liệu trọng tâm" : "Khám phá tài liệu")}</div>
                <div class="sug-desc">${esc(sq.question)}</div>
              </div>
            </button>
          `
          )
          .join("");
        dynamicStarterGrid.querySelectorAll(".suggestion-card").forEach((btn) => {
          btn.addEventListener("click", () => {
            const q = btn.getAttribute("data-prompt");
            if (q && typeof hooks().sendPrompt === "function") hooks().sendPrompt(q);
          });
        });
      }
    } catch (err) {
      briefingBulletsHost.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    }
  }

  if (briefingRefreshBtn) briefingRefreshBtn.addEventListener("click", () => loadNotebookBriefing(true));
  if (briefingMindmapBtn) {
    briefingMindmapBtn.addEventListener("click", () => {
      if (typeof hooks().sendPrompt === "function") {
        hooks().sendPrompt("Vẽ sơ đồ tư duy tổng hợp các tài liệu đang bật");
      } else {
        setStudioTab("mindmap");
        runMindmap();
      }
    });
  }
  if (briefingQuizBtn) {
    briefingQuizBtn.addEventListener("click", () => {
      setStudioTab("quiz");
      runQuiz();
    });
  }
  if (briefingAudioBtn) {
    briefingAudioBtn.addEventListener("click", () => {
      setStudioTab("summary");
      runAudioOverview();
    });
  }

  // --- Source Highlight Viewer (Click [1] -> Full Section Context + Highlighted Sentence & Span) ---
  async function openSourceViewer(cit) {
    if (!cit || !cit.doc_id || !srcOutput) return;
    setStudioTab("source");
    if (srcActions) srcActions.classList.add("hidden");
    srcOutput.innerHTML = `<div class="studio-loading">Đang mở ngữ cảnh tài liệu &amp; định vị câu bằng chứng...</div>`;
    try {
      const qs = new URLSearchParams();
      const sentId = cit.highlight_sentence_id || cit.sentence_id || "";
      const spText = cit.highlight_span_text || cit.span_text || "";
      if (cit.chunk_id) qs.set("chunk_id", cit.chunk_id);
      if (sentId) qs.set("sentence_id", sentId);
      if (cit.highlight_start != null) qs.set("highlight_start", String(cit.highlight_start));
      if (cit.highlight_end != null) qs.set("highlight_end", String(cit.highlight_end));
      if (cit.highlight_span_start != null) qs.set("span_start", String(cit.highlight_span_start));
      if (cit.highlight_span_end != null) qs.set("span_end", String(cit.highlight_span_end));
      if (spText) qs.set("span_text", spText);
      if (cit.document_version != null) qs.set("version", String(cit.document_version));

      const nbId = studioState.activeNotebookId || "default";
      const res = await fetch(
        `/api/notebooks/${encodeURIComponent(nbId)}/sources/${encodeURIComponent(cit.doc_id)}/context?${qs.toString()}`
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không tải được ngữ cảnh tài liệu");
      studioState.lastSourceContext = { ...data, citation: cit };

      if (srcMeta) {
        const pgTxt = data.page_number ? `Trang ${data.page_number}` : "Nguồn cục bộ";
        srcMeta.innerHTML = `
          <span class="studio-badge ok">${esc(data.doc_name)} (v${data.document_version})</span>
          <span class="studio-badge">${esc(data.section || "Toàn văn")}</span>
          <span class="studio-badge">${esc(pgTxt)}</span>
          ${data.version_warning ? `<div class="src-ver-warn">⚠ ${esc(data.version_warning)}</div>` : ""}
        `;
      }
      if (srcActions) srcActions.classList.remove("hidden");

      const full = String(data.context_text || "");
      const hl = data.highlight || {};
      const sA = Math.max(0, Math.min(full.length, Number(hl.sentence_start_utf16 ?? 0)));
      const sB = Math.max(sA, Math.min(full.length, Number(hl.sentence_end_utf16 ?? 0)));
      const spA = hl.span_start_utf16 != null ? Number(hl.span_start_utf16) : null;
      const spB = hl.span_end_utf16 != null ? Number(hl.span_end_utf16) : null;

      let sentInnerHtml = esc(full.slice(sA, sB));
      if (spA != null && spB != null && spA >= sA && spB <= sB && spB > spA) {
        const preSp = esc(full.slice(sA, spA));
        const midSp = esc(full.slice(spA, spB));
        const postSp = esc(full.slice(spB, sB));
        sentInnerHtml = `${preSp}<mark class="src-hl-span">${midSp}</mark>${postSp}`;
      }

      const preHtml = esc(full.slice(0, sA)).replace(/\n/g, "<br/>");
      const postHtml = esc(full.slice(sB)).replace(/\n/g, "<br/>");
      srcOutput.innerHTML = `<div class="src-viewer-box">${preHtml}<mark id="srcActiveHighlight" class="src-hl-sent">${sentInnerHtml.replace(/\n/g, "<br/>")}</mark>${postHtml}</div>`;

      const markEl = $id("srcActiveHighlight");
      if (markEl) {
        const reducedMotion = typeof window !== "undefined" && window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        markEl.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "center" });
      }
    } catch (err) {
      srcOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    }
  }

  if (srcPinBtn) {
    srcPinBtn.addEventListener("click", () => {
      const ctx = studioState.lastSourceContext;
      if (!ctx) return;
      pinNote({
        title: `Trích dẫn: ${ctx.doc_name} • ${ctx.section}`,
        content: (ctx.highlight && ctx.highlight.sentence_text) || (ctx.citation && ctx.citation.text) || "",
        note_type: "source_quote",
        citations: ctx.citation ? [ctx.citation] : [],
      });
    });
  }
  if (srcAskBtn) {
    srcAskBtn.addEventListener("click", () => {
      const ctx = studioState.lastSourceContext;
      if (!ctx || typeof hooks().sendPrompt !== "function") return;
      hooks().sendPrompt(
        `Trong tài liệu "${ctx.doc_name}", giải thích chi tiết và nêu các điểm quan trọng của mục "${ctx.section}"?`,
        { activeDocIds: [ctx.doc_id] }
      );
    });
  }

  // --- Pinned Studio Notes (SQLite per Notebook, Strictly Isolated from RAG Index) ---
  async function loadNotes() {
    if (!notesOutput) return;
    const nbId = studioState.activeNotebookId || "default";
    try {
      const res = await fetch(`/api/notebooks/${encodeURIComponent(nbId)}/notes`, { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const notes = data.notes || [];
      if (notesTelemetry) {
        notesTelemetry.innerHTML = `<span class="studio-badge">${notes.length} ghi chú đã lưu</span>
          <span class="studio-badge ok">Tách khỏi RAG Index</span>`;
      }
      if (!notes.length) {
        notesOutput.innerHTML = `<div class="studio-empty">Chưa có ghi chú nào trong sổ tay này. Nhấn <b>Ghim</b> ở câu trả lời hoặc tạo ghi chú cá nhân ở trên.</div>`;
        return;
      }
      const typeLabels = {
        answer_note: { cls: "ok", lbl: "Trích xuất AI" },
        source_quote: { cls: "warn", lbl: "Trích dẫn nguồn" },
        study_summary: { cls: "", lbl: "Bản tóm tắt" },
        personal_note: { cls: "muted", lbl: "Ghi chú cá nhân" },
      };
      notesOutput.innerHTML = notes
        .map((n) => {
          const tm = typeLabels[n.note_type] || typeLabels.answer_note;
          const citBtns = (n.citations || [])
            .slice(0, 4)
            .map((c, ci) => {
              const rawIdx = c && c.index != null && String(c.index).trim() !== "" ? c.index : ci + 1;
              const safeIdx = Number.isFinite(Number(rawIdx)) ? String(Number(rawIdx)) : esc(String(rawIdx));
              return `<button type="button" class="briefing-cit-btn note-cit-btn" data-nid="${esc(n.note_id)}" data-ci="${ci}">[${safeIdx}] ${esc((c && c.doc_name ? c.doc_name : "").slice(0, 22))}</button>`;
            })
            .join(" ");
          const noteContent = String(n.content || "");
          return `
            <div class="note-card" data-note-id="${esc(n.note_id)}">
              <div class="note-card-head">
                <span class="studio-badge ${tm.cls}">${tm.lbl}</span>
                <button type="button" class="mini-action-btn danger note-del-btn" data-nid="${esc(n.note_id)}">Xóa</button>
              </div>
              <div class="note-card-title">${esc(n.title)}</div>
              <div class="note-card-body">${renderStudioMd(noteContent.slice(0, 700))}${noteContent.length > 700 ? "…" : ""}</div>
              ${citBtns ? `<div class="note-cit-row">${citBtns}</div>` : ""}
            </div>
          `;
        })
        .join("");

      const notesById = {};
      notes.forEach((n) => {
        notesById[n.note_id] = n;
      });
      notesOutput.querySelectorAll(".note-del-btn").forEach((b) => {
        b.addEventListener("click", async () => {
          const nid = b.getAttribute("data-nid");
          try {
            const delRes = await fetch(`/api/notebooks/${encodeURIComponent(nbId)}/notes/${encodeURIComponent(nid)}`, { method: "DELETE" });
            if (!delRes.ok) {
              const errData = await delRes.json().catch(() => ({}));
              toast(errData.detail || `Không thể xóa ghi chú (HTTP ${delRes.status})`);
              return;
            }
            await loadNotes();
            await loadNotebooks(false);
            toast("Đã xóa ghi chú");
          } catch (_) {
            toast("Không thể xóa ghi chú do lỗi kết nối");
          }
        });
      });
      notesOutput.querySelectorAll(".note-cit-btn").forEach((b) => {
        b.addEventListener("click", () => {
          const n = notesById[b.getAttribute("data-nid")];
          const cit = n && (n.citations || [])[Number(b.getAttribute("data-ci"))];
          if (cit) openSourceViewer(cit);
        });
      });
    } catch (_) {}
  }

  async function pinNote(payload) {
    const nbId = studioState.activeNotebookId || "default";
    const res = await fetch(`/api/notebooks/${encodeURIComponent(nbId)}/notes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      await loadNotes();
      await loadNotebooks(false);
      setStudioTab("notes");
      toast("Đã ghim vào Ghi chú sổ tay");
    } else {
      toast("Không thể ghim ghi chú");
    }
  }

  if (addNoteBtn) {
    addNoteBtn.addEventListener("click", async () => {
      const title = (noteTitleInput && noteTitleInput.value.trim()) || "Ghi chú cá nhân";
      const content = (noteBodyInput && noteBodyInput.value.trim()) || "";
      if (!content) {
        toast("Hãy nhập nội dung ghi chú cá nhân.");
        return;
      }
      await pinNote({ title, content, note_type: "personal_note", citations: [] });
      if (noteTitleInput) noteTitleInput.value = "";
      if (noteBodyInput) noteBodyInput.value = "";
    });
  }
  if (sumPinBtn) {
    sumPinBtn.addEventListener("click", () => {
      if (!studioState.lastSummary?.export_markdown) return;
      pinNote({
        title: studioState.lastSummary.title || "Bản tóm tắt Study Studio",
        content: studioState.lastSummary.export_markdown,
        note_type: "study_summary",
        citations: studioState.lastSummary.citations || [],
      });
    });
  }

  // --- Offline Audio Overview Script + Strict Local OS Voice Playback ---
  function stopLocalAudio() {
    if (window.speechSynthesis) {
      try {
        window.speechSynthesis.cancel();
      } catch (_) {}
    }
    if (audioStatus) audioStatus.textContent = "Đã dừng phát âm thanh cục bộ.";
  }

  function playLocalAudioScript() {
    const data = studioState.lastAudioScript;
    if (!data || !Array.isArray(data.turns) || !data.turns.length) return;
    if (!window.speechSynthesis) {
      if (audioStatus) audioStatus.textContent = "Trình duyệt không hỗ trợ Web Speech cục bộ — dùng nút Tải .md để đọc kịch bản.";
      return;
    }
    stopLocalAudio();
    const localVoices = (window.speechSynthesis.getVoices() || []).filter((v) => v.localService === true);
    if (!localVoices.length) {
      if (audioStatus) {
        audioStatus.textContent =
          "Máy chưa cài giọng đọc cục bộ (localService=true). Không gọi TTS đám mây (Air-Gap) — hãy xem/tải kịch bản bên dưới.";
      }
      toast("Không có giọng đọc offline cục bộ — đã giữ chế độ kịch bản văn bản.");
      return;
    }
    const viLocal = localVoices.filter((v) => /^vi/i.test(v.lang));
    const pool = viLocal.length ? viLocal : localVoices;
    if (audioStatus) {
      audioStatus.textContent = `Đang phát giọng cục bộ: ${pool[0].name} (${pool[0].lang}, localService=true)`;
    }
    data.turns.forEach((turn, i) => {
      const utt = new SpeechSynthesisUtterance(turn.text);
      utt.voice = pool[i % pool.length];
      utt.lang = pool[i % pool.length].lang;
      utt.rate = turn.role === "host" ? 1.03 : 0.98;
      utt.pitch = turn.role === "host" ? 1.05 : 0.95;
      if (i === data.turns.length - 1) {
        utt.onend = () => {
          if (audioStatus) audioStatus.textContent = "Đã phát xong Audio Overview cục bộ.";
        };
      }
      window.speechSynthesis.speak(utt);
    });
  }

  async function runAudioOverview() {
    const cur = getActiveNotebookObj();
    const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
    const activeIds = (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
    if (!activeIds.length) {
      toast("Hãy bật ít nhất 1 tài liệu trước khi tạo Audio Overview.");
      return;
    }
    stopLocalAudio();
    if (audioRunBtn) audioRunBtn.disabled = true;
    sumOutput.innerHTML = `<div class="studio-loading">Đang dựng kịch bản Audio Overview 2 giọng đọc (100% Zero-LLM)...</div>`;
    try {
      const res = await fetch(`/api/notebooks/${encodeURIComponent(cur.notebook_id)}/audio-script`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_ids: activeIds }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi tạo Audio Overview");
      studioState.lastAudioScript = data;
      studioState.lastSummary = {
        export_markdown: data.export_markdown,
        citations: data.citations || [],
        title: `Audio Overview: ${cur.title}`,
      };
      if (sumCopyBtn) sumCopyBtn.disabled = !data.export_markdown;
      if (sumPinBtn) sumPinBtn.disabled = !data.export_markdown;
      if (audioPlayerBar) audioPlayerBar.classList.remove("hidden");
      if (audioStatus) audioStatus.textContent = `Sẵn sàng phát ${data.turns.length} lượt thoại (chỉ dùng giọng cục bộ localService=true)`;
      if (sumTelemetry) {
        sumTelemetry.innerHTML = `
          <span class="studio-badge ok">${data.doc_count}/${data.requested_doc_count || data.doc_count} tài liệu</span>
          <span class="studio-badge">${data.turns.length} lượt thoại</span>
          <div class="studio-prov-line">Kịch bản: 100% Zero-LLM (SA-CMS + H3/H5/H1) • Phát âm: Local OS TTS</div>
        `;
      }
      const citsByIdx = {};
      (data.citations || []).forEach((c) => {
        citsByIdx[c.index] = c;
      });
      sumOutput.innerHTML = (data.turns || [])
        .map(
          (t) => `<div class="audio-turn audio-role-${esc(t.role)}">
            <div class="audio-speaker">${esc(t.speaker)} ${t.cit_index ? `<button type="button" class="briefing-cit-btn" data-cit-idx="${esc(t.cit_index)}">[${esc(t.cit_index)}]</button>` : ""}</div>
            <div class="audio-text">${esc(t.text)}</div>
          </div>`
        )
        .join("");
      sumOutput.querySelectorAll(".briefing-cit-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const cit = citsByIdx[Number(btn.getAttribute("data-cit-idx"))];
          if (cit) openSourceViewer(cit);
        });
      });
    } catch (err) {
      sumOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    } finally {
      if (audioRunBtn) audioRunBtn.disabled = false;
    }
  }

  if (audioRunBtn) audioRunBtn.addEventListener("click", runAudioOverview);
  if (audioPlayBtn) audioPlayBtn.addEventListener("click", playLocalAudioScript);
  if (audioStopBtn) audioStopBtn.addEventListener("click", stopLocalAudio);
  if (audioDownloadBtn) {
    audioDownloadBtn.addEventListener("click", () => {
      if (!studioState.lastAudioScript?.export_markdown) return;
      const blob = new Blob([studioState.lastAudioScript.export_markdown], { type: "text/markdown;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `struct_hope_audio_overview.md`;
      a.click();
      URL.revokeObjectURL(a.href);
      toast("Đã tải xuống kịch bản Audio Overview (.md)");
    });
  }

  function showMindmap(data) {
    if (!data) return;
    setStudioOpen(true);
    setStudioTab("mindmap");
    renderMindmap(data);
  }

  function syncMindmapFromChat(data) {
    if (!data || !Array.isArray(data.nodes) || !data.nodes.length) return;
    renderMindmap(data);
  }

  // ========================================================================
  // v9.5 Zero-LLM Studio Artifacts: Flashcards (CSS Flip), Slides (Print PDF), Infographic SVG
  // ========================================================================
  function getActiveEnabledDocIds() {
    const st = typeof hooks().getState === "function" ? hooks().getState() : { documents: [] };
    return (st.documents || []).filter((d) => d.enabled).map((d) => d.doc_id);
  }

  let _fcCards = [];
  let _fcIdx = 0;
  let _fcFlipped = false;
  let _fcKnown = new Set();

  function renderFlashcardDeck() {
    if (!fcOutput) return;
    if (!_fcCards.length) {
      if (fcProgress) fcProgress.classList.add("hidden");
      fcOutput.innerHTML = `<div class="studio-empty">Không tìm thấy đủ dữ kiện để tạo thẻ ghi nhớ trong tài liệu đang bật.</div>`;
      return;
    }
    if (fcProgress) {
      fcProgress.classList.remove("hidden");
      fcProgress.textContent = `${_fcKnown.size} / ${_fcCards.length} đã thuộc`;
    }
    const card = _fcCards[_fcIdx];
    const isKnown = _fcKnown.has(card.card_id);
    fcOutput.innerHTML = `
      <div class="fc-deck-wrap">
        <div class="fc-card-stage ${_fcFlipped ? "is-flipped" : ""}" id="fcFlipCard" tabindex="0" role="button" aria-label="Lật thẻ ghi nhớ">
          <div class="fc-card-inner">
            <div class="fc-face fc-front">
              <div class="fc-meta-row">
                <span class="studio-badge">${esc(card.tag || "Dữ kiện")}</span>
                <span class="fc-counter">Thẻ ${_fcIdx + 1} / ${_fcCards.length}</span>
              </div>
              <div class="fc-question">${esc(card.front)}</div>
              <div class="fc-hint">Bấm vào thẻ để lật xem đáp án gốc</div>
            </div>
            <div class="fc-face fc-back">
              <div class="fc-meta-row">
                <span class="studio-badge ok">Đáp án xác thực</span>
                <button type="button" class="briefing-cit-btn" id="fcJumpSourceBtn">[${esc(card.cit_index ?? 1)}] Xem nguồn</button>
              </div>
              <div class="fc-answer">${esc(card.back)}</div>
              <blockquote class="fc-quote">"${esc(card.context_quote || "")}"</blockquote>
              <div class="fc-source-line">${esc(card.doc_name)} • ${esc(card.section)}</div>
            </div>
          </div>
        </div>
        <div class="studio-btn-row fc-nav-row">
          <button type="button" class="mini-action-btn" id="fcPrevBtn" ${_fcIdx === 0 ? "disabled" : ""}>← Trước</button>
          <button type="button" class="mini-action-btn ${isKnown ? "primary" : ""}" id="fcToggleKnownBtn">${isKnown ? "✓ Đã thuộc" : "Đánh dấu đã thuộc"}</button>
          <button type="button" class="mini-action-btn" id="fcNextBtn" ${_fcIdx >= _fcCards.length - 1 ? "disabled" : ""}>Tiếp →</button>
        </div>
      </div>
    `;
    const flipEl = $id("fcFlipCard");
    if (flipEl) {
      const toggleFlip = (ev) => {
        if (ev.target && ev.target.closest("#fcJumpSourceBtn")) return;
        _fcFlipped = !_fcFlipped;
        flipEl.classList.toggle("is-flipped", _fcFlipped);
      };
      flipEl.addEventListener("click", toggleFlip);
      flipEl.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " " || ev.key === "Spacebar") {
          if (ev.target && ev.target.closest("#fcJumpSourceBtn")) return;
          ev.preventDefault();
          toggleFlip(ev);
        }
      });
    }
    const jumpBtn = $id("fcJumpSourceBtn");
    if (jumpBtn) {
      jumpBtn.addEventListener("click", () => {
        openSourceViewer({
          doc_id: card.doc_id,
          doc_name: card.doc_name,
          document_version: card.document_version,
          chunk_id: card.chunk_id,
          sentence_id: card.sentence_id,
          span_text: card.back,
        });
      });
    }
    const prevBtn = $id("fcPrevBtn");
    const nextBtn = $id("fcNextBtn");
    const knownBtn = $id("fcToggleKnownBtn");
    if (prevBtn) prevBtn.addEventListener("click", () => { if (_fcIdx > 0) { _fcIdx -= 1; _fcFlipped = false; renderFlashcardDeck(); } });
    if (nextBtn) nextBtn.addEventListener("click", () => { if (_fcIdx < _fcCards.length - 1) { _fcIdx += 1; _fcFlipped = false; renderFlashcardDeck(); } });
    if (knownBtn) {
      knownBtn.addEventListener("click", () => {
        if (_fcKnown.has(card.card_id)) _fcKnown.delete(card.card_id);
        else _fcKnown.add(card.card_id);
        renderFlashcardDeck();
      });
    }
  }

  async function runFlashcards() {
    const activeIds = getActiveEnabledDocIds();
    if (!activeIds.length) {
      toast("Hãy bật ít nhất 1 tài liệu ở cột Nguồn để tạo Thẻ ghi nhớ.");
      return;
    }
    if (fcRunBtn) fcRunBtn.disabled = true;
    if (fcOutput) fcOutput.innerHTML = `<div class="studio-loading">Đang trích xuất Thẻ ghi nhớ (FactGraph + Head 5 Zero-LLM)...</div>`;
    try {
      const res = await fetch("/api/studio/flashcards", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notebook_id: studioState.activeNotebookId || "default", doc_ids: activeIds, max_items: 12 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi tạo Thẻ ghi nhớ");
      _fcCards = data.cards || [];
      _fcIdx = 0;
      _fcFlipped = false;
      _fcKnown = new Set();
      if (fcTelemetry) {
        fcTelemetry.innerHTML = `
          <span class="studio-badge ok">${_fcCards.length} thẻ</span>
          <span class="studio-badge">${esc(data.telemetry?.latency_ms ?? 0)} ms</span>
          <div class="studio-prov-line">${esc(data.telemetry?.algorithm || "FactGraph + Head 5")}</div>
        `;
      }
      renderFlashcardDeck();
    } catch (err) {
      if (fcOutput) fcOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    } finally {
      if (fcRunBtn) fcRunBtn.disabled = false;
    }
  }

  let _slData = null;
  let _slIdx = 0;

  function renderSlidesDeck() {
    if (!slOutput || !_slData) return;
    const slides = _slData.slides || [];
    if (!slides.length) {
      slOutput.innerHTML = `<div class="studio-empty">Không đủ nội dung để dựng slide từ tài liệu đang bật.</div>`;
      return;
    }
    const s = slides[_slIdx];
    const kpiHtml = (s.kpis || []).length
      ? `<div class="sl-kpi-row">${s.kpis.map((k) => `<div class="sl-kpi"><div class="sl-kpi-val">${esc(k.value)}</div><div class="sl-kpi-lbl">${esc(k.label)}</div></div>`).join("")}</div>`
      : "";
    const bulletsHtml = (s.bullets || [])
      .map(
        (b, bi) => `<li>${esc(b.text)} ${b.cit_index ? `<button type="button" class="briefing-cit-btn sl-cit-btn" data-bi="${bi}">[${esc(String(b.cit_index))}]</button>` : ""}</li>`
      )
      .join("");
    slOutput.innerHTML = `
      <div class="sl-deck-wrap">
        <article class="sl-stage sl-kind-${esc(s.kind)}">
          <div class="sl-head">
            <span class="studio-badge">Slide ${s.slide_no} / ${slides.length}</span>
            <span class="sl-sub">${esc(s.subtitle || "")}</span>
          </div>
          <h4 class="sl-title">${esc(s.title)}</h4>
          ${kpiHtml}
          <ul class="sl-bullets">${bulletsHtml}</ul>
        </article>
        <div class="studio-btn-row sl-nav-row">
          <button type="button" class="mini-action-btn" id="slPrevBtn" ${_slIdx === 0 ? "disabled" : ""}>← Slide trước</button>
          <button type="button" class="mini-action-btn" id="slNextBtn" ${_slIdx >= slides.length - 1 ? "disabled" : ""}>Slide tiếp →</button>
        </div>
      </div>
    `;
    slOutput.querySelectorAll(".sl-cit-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const b = (s.bullets || [])[Number(btn.getAttribute("data-bi"))];
        if (b && b.doc_id) {
          openSourceViewer({ doc_id: b.doc_id, doc_name: b.doc_name, chunk_id: b.chunk_id, sentence_id: b.sentence_id });
        }
      });
    });
    const prevBtn = $id("slPrevBtn");
    const nextBtn = $id("slNextBtn");
    if (prevBtn) prevBtn.addEventListener("click", () => { if (_slIdx > 0) { _slIdx -= 1; renderSlidesDeck(); } });
    if (nextBtn) nextBtn.addEventListener("click", () => { if (_slIdx < slides.length - 1) { _slIdx += 1; renderSlidesDeck(); } });
  }

  function printSlidesToPdf() {
    if (!_slData || !(_slData.slides || []).length) return;
    const win = window.open("", "_blank", "width=1024,height=720");
    if (!win) {
      toast("Trình duyệt đang chặn cửa sổ in. Hãy cho phép pop-up rồi bấm lại.");
      return;
    }
    const pages = (_slData.slides || [])
      .map(
        (s) => `
          <section class="print-slide">
            <div class="ps-meta">Slide ${s.slide_no} • ${esc(s.subtitle || "")}</div>
            <h2>${esc(s.title)}</h2>
            ${(s.kpis || []).length ? `<div class="ps-kpis">${s.kpis.map((k) => `<div class="ps-kpi"><b>${esc(k.value)}</b><span>${esc(k.label)}</span></div>`).join("")}</div>` : ""}
            <ul>${(s.bullets || []).map((b) => `<li>${esc(b.text)}${b.cit_index ? ` [${esc(String(b.cit_index))}]` : ""}</li>`).join("")}</ul>
          </section>`
      )
      .join("");
    win.document.write(`<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>${esc(_slData.title || "Slides")}</title>
      <style>
        @page { size: landscape; margin: 14mm; }
        body { font-family: system-ui, -apple-system, sans-serif; color: #0f172a; margin: 0; background: #fff; }
        .print-slide { page-break-after: always; border: 1px solid #cbd5e1; border-radius: 12px; padding: 28px 34px; min-height: 82vh; box-sizing: border-box; }
        .print-slide:last-child { page-break-after: auto; }
        .ps-meta { font-size: 12px; color: #475569; margin-bottom: 8px; }
        h2 { margin: 0 0 16px; font-size: 24px; color: #1e293b; }
        .ps-kpis { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
        .ps-kpi { border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 14px; background: #f8fafc; }
        .ps-kpi b { display: block; font-size: 18px; color: #2563eb; }
        .ps-kpi span { font-size: 12px; color: #475569; }
        ul { line-height: 1.65; font-size: 15px; padding-left: 20px; }
        li { margin-bottom: 8px; }
      </style></head><body>${pages}</body></html>`);
    win.document.close();
    win.focus();
    setTimeout(() => win.print(), 250);
  }

  async function runSlides() {
    const activeIds = getActiveEnabledDocIds();
    if (!activeIds.length) {
      toast("Hãy bật ít nhất 1 tài liệu ở cột Nguồn để dựng Bản trình bày.");
      return;
    }
    if (slRunBtn) slRunBtn.disabled = true;
    if (slOutput) slOutput.innerHTML = `<div class="studio-loading">Đang dựng Bản trình bày 100% Zero-LLM...</div>`;
    try {
      const res = await fetch("/api/studio/slides", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notebook_id: studioState.activeNotebookId || "default", doc_ids: activeIds, max_items: 10 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi dựng Slide");
      _slData = data;
      _slIdx = 0;
      if (slPrintBtn) slPrintBtn.disabled = !(data.slides || []).length;
      if (slTelemetry) {
        slTelemetry.innerHTML = `
          <span class="studio-badge ok">${(data.slides || []).length} slide</span>
          <span class="studio-badge">${esc(data.telemetry?.latency_ms ?? 0)} ms</span>
          <div class="studio-prov-line">${esc(data.telemetry?.algorithm || "SA-CMS + FactGraph")}</div>
        `;
      }
      renderSlidesDeck();
    } catch (err) {
      if (slOutput) slOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    } finally {
      if (slRunBtn) slRunBtn.disabled = false;
    }
  }

  async function runInfographic() {
    const activeIds = getActiveEnabledDocIds();
    if (!activeIds.length) {
      toast("Hãy bật ít nhất 1 tài liệu ở cột Nguồn để tổng hợp KPI.");
      return;
    }
    if (igRunBtn) igRunBtn.disabled = true;
    if (igOutput) igOutput.innerHTML = `<div class="studio-loading">Đang trích xuất KPI &amp; vẽ biểu đồ SVG nội tuyến...</div>`;
    try {
      const res = await fetch("/api/studio/infographic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notebook_id: studioState.activeNotebookId || "default", doc_ids: activeIds, max_items: 8 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi tạo Infographic");
      const kpis = data.kpi_cards || [];
      const charts = data.charts || [];
      if (igTelemetry) {
        igTelemetry.innerHTML = `
          <span class="studio-badge ok">${kpis.length} KPI</span>
          <span class="studio-badge">${charts.length} biểu đồ SVG</span>
          <span class="studio-badge">${esc(data.telemetry?.latency_ms ?? 0)} ms</span>
        `;
      }
      if (!kpis.length && !charts.length) {
        igOutput.innerHTML = `<div class="studio-empty">Tài liệu đang bật không có đủ số liệu có đơn vị để lập KPI hoặc biểu đồ tương thích.</div>`;
        return;
      }
      const kpiHtml = kpis.length
        ? `<div class="ig-kpi-grid">${kpis
            .map(
              (k, ki) => `<button type="button" class="ig-kpi-card" data-ki="${ki}" title="${esc(k.sentence_text)}">
                <div class="ig-kpi-val">${esc(k.value_surface)}</div>
                <div class="ig-kpi-subj">${esc(k.subject)}</div>
                <div class="ig-kpi-doc">[${esc(String(k.cit_index ?? ""))}] ${esc(k.doc_name)}</div>
              </button>`
            )
            .join("")}</div>`
        : "";
      const chartsHtml = charts
        .map((ch, ci) => {
          const rowH = 30;
          const svgH = Math.max(40, (ch.bars || []).length * rowH + 10);
          const barsSvg = (ch.bars || [])
            .map((b, bi) => {
              const y = bi * rowH + 4;
              const pct = Math.max(0, Math.min(100, Number(b.pct_width) || 10));
              const barW = Math.max(8, Math.round(pct * 1.4));
              const rawVal = String(b.value_surface || "");
              const shortVal = rawVal.length > 16 ? `${rawVal.slice(0, 15)}…` : rawVal;
              return `
                <g class="ig-svg-row" data-ci="${ci}" data-bi="${bi}" style="cursor:pointer;">
                  <title>${esc(b.subject || "")}: ${esc(rawVal)} [${esc(String(b.cit_index ?? ""))}]</title>
                  <text x="0" y="${y + 15}" class="ig-svg-lbl">${esc((b.subject || "").slice(0, 18))}</text>
                  <rect x="115" y="${y + 3}" width="${barW}" height="18" rx="4" class="ig-svg-bar" />
                  <text x="${120 + barW}" y="${y + 16}" class="ig-svg-val">${esc(shortVal)} [${esc(String(b.cit_index ?? ""))}]</text>
                </g>`;
            })
            .join("");
          return `
            <div class="ig-chart-card">
              <div class="ig-chart-title">${esc(ch.dimension_label)}</div>
              <svg viewBox="0 0 380 ${svgH}" class="ig-svg" role="img" aria-label="${esc(ch.dimension_label)}">${barsSvg}</svg>
            </div>`;
        })
        .join("");
      igOutput.innerHTML = `${kpiHtml}${chartsHtml}`;
      igOutput.querySelectorAll(".ig-kpi-card").forEach((el) => {
        el.addEventListener("click", () => {
          const k = kpis[Number(el.getAttribute("data-ki"))];
          if (k) openSourceViewer({ doc_id: k.doc_id, doc_name: k.doc_name, document_version: k.document_version, chunk_id: k.chunk_id, sentence_id: k.sentence_id, span_text: k.value_surface });
        });
      });
      igOutput.querySelectorAll(".ig-svg-row").forEach((el) => {
        el.addEventListener("click", () => {
          const ch = charts[Number(el.getAttribute("data-ci"))];
          const b = ch && (ch.bars || [])[Number(el.getAttribute("data-bi"))];
          if (b) openSourceViewer({ doc_id: b.doc_id, doc_name: b.doc_name, document_version: b.document_version, chunk_id: b.chunk_id, sentence_id: b.sentence_id, span_text: b.value_surface });
        });
      });
    } catch (err) {
      if (igOutput) igOutput.innerHTML = `<div class="studio-error">${esc(err.message)}</div>`;
    } finally {
      if (igRunBtn) igRunBtn.disabled = false;
    }
  }

  if (fcRunBtn) fcRunBtn.addEventListener("click", runFlashcards);
  if (slRunBtn) slRunBtn.addEventListener("click", runSlides);
  if (slPrintBtn) slPrintBtn.addEventListener("click", printSlidesToPdf);
  if (igRunBtn) igRunBtn.addEventListener("click", runInfographic);

  // Re-render SVG mindmaps smoothly when user switches Dark / Light theme
  if (typeof MutationObserver !== "undefined") {
    new MutationObserver(() => {
      if (studioState.lastMindmap) renderMindmap(studioState.lastMindmap);
    }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }

  // Expose Studio API to app.js
  window._hopeStudyStudio = {
    syncStudioDocs,
    focusSingleDocument,
    setStudioOpen,
    setStudioTab,
    loadDashboardAlgorithmMap,
    getFocusDocId: () => studioState.focusDocId,
    getActiveNotebookId: () => studioState.activeNotebookId || "default",
    openSourceViewer,
    pinNote,
    loadNotebookBriefing,
    showMindmap,
    syncMindmapFromChat,
  };

  // Initial sync once app.js hydrates documents
  setTimeout(() => {
    syncStudioDocs();
    loadNotebooks(false);
  }, 600);
})();
