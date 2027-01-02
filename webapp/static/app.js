/* ==========================================================================
   HOPE DocChat — Gemini / ChatGPT Style Interactive Client
   ========================================================================== */

const STORAGE_SESSIONS_KEY = "hope_docchat_sessions_v1";
const STORAGE_THEME_KEY = "hope_docchat_theme_v1";
const STORAGE_MODE_KEY = "hope_docchat_mode_v1";

const state = {
  user: (() => {
    try {
      return JSON.parse(localStorage.getItem("sa_cms_auth_user") || "null");
    } catch {
      return null;
    }
  })(),
  sessions: [],
  activeSessionId: null,
  documents: [],
  hasHiddenBuiltins: false,
  modes: [],
  activeMode: ["hybrid_sa_cms", "pure_sa_cms"].includes(localStorage.getItem(STORAGE_MODE_KEY))
    ? localStorage.getItem(STORAGE_MODE_KEY)
    : "hybrid_sa_cms",
  isStreaming: false,
  abortController: null,
  lastGates: null,
  selfStudyDocId: null,
  activeView: "chat",
  benchData: null,
  pplLogScale: true,
  benchTimer: null,
};

// DOM References
const $ = (id) => document.getElementById(id);
const sidebar = $("sidebar");
const sidebarBackdrop = $("sidebarBackdrop");
const toggleSidebarBtn = $("toggleSidebarBtn");
const newChatBtn = $("newChatBtn");
const chatHistoryList = $("chatHistoryList");
const docList = $("docList");
const docCountBadge = $("docCountBadge");
const sidebarUploadBtn = $("sidebarUploadBtn");
const sidebarFolderBtn = $("sidebarFolderBtn");
const onlyUploadedDocsBtn = $("onlyUploadedDocsBtn");
const uncheckAllDocsBtn = $("uncheckAllDocsBtn");
const folderInput = $("folderInput");
const clearAllDocsBtn = $("clearAllDocsBtn");
const restoreDocsBtn = $("restoreDocsBtn");
const hwStatusText = $("hwStatusText");

const modelPickerBtn = $("modelPickerBtn");
const activeModelLabel = $("activeModelLabel");
const modelDropdown = $("modelDropdown");

const themeToggleBtn = $("themeToggleBtn");
const iconSun = $("iconSun");
const iconMoon = $("iconMoon");
const themeLabel = $("themeLabel");

const chatViewport = $("chatViewport");
const welcomeHero = $("welcomeHero");
const messagesList = $("messagesList");

const chatForm = $("chatForm");
const promptInput = $("promptInput");
const sendBtn = $("sendBtn");
const sendIcon = $("sendIcon");
const stopIcon = $("stopIcon");
const attachBtn = $("attachBtn");
const fileInput = $("fileInput");
const composerScopeInfo = $("composerScopeInfo");

const dropOverlay = $("dropOverlay");
const toastEl = $("toast");
const citationModal = $("citationModal");
const modalDocName = $("modalDocName");
const modalSection = $("modalSection");
const modalContent = $("modalContent");
const closeModalBtn = $("closeModalBtn");

const inspectorPanel = $("inspectorPanel");
const toggleInspectorBtn = $("toggleInspectorBtn");
const closeInspectorMobileBtn = $("closeInspectorMobileBtn");
const inspectorModeTag = $("inspectorModeTag");
const l0BackendBadge = $("l0BackendBadge");
const l0StatsText = $("l0StatsText");
const rq3ModeSwitcher = $("rq3ModeSwitcher");
const gateBar1 = $("gateBar1");
const gateBar2 = $("gateBar2");
const gateBar3 = $("gateBar3");
const gateVal1 = $("gateVal1");
const gateVal2 = $("gateVal2");
const gateVal3 = $("gateVal3");
const gateM0Badge = $("gateM0Badge");
const gateInsightText = $("gateInsightText");
const selfStudyDocSelect = $("selfStudyDocSelect");
const selfStudyList = $("selfStudyList");
const selfStudySecCount = $("selfStudySecCount");
const consolidateSelfStudyBtn = $("consolidateSelfStudyBtn");
const versionFileInput = $("versionFileInput");
const backupMemoryBtn = $("backupMemoryBtn");
const snapshotList = $("snapshotList");
let pendingVersionDocId = null;
const networkStatusBadge = $("networkStatusBadge");
const networkStatusLabel = $("networkStatusLabel");
const webSearchToggleBtn = $("webSearchToggleBtn");
const webSearchToggleLabel = $("webSearchToggleLabel");

// Internal Mode & Always-On Background Hybrid RRF State (0% external AI/Web calls)
state.isOnline = false;
state.allowOnline = false;
state._prevWebPref = false;
state._netInitialized = false;
state.useHybridRetrieval = true;

function syncWebToggleUI() {
  if (!webSearchToggleBtn || !webSearchToggleLabel) return;
  state.allowOnline = false;
  webSearchToggleBtn.disabled = true;
  webSearchToggleBtn.classList.remove("active");
  webSearchToggleBtn.setAttribute("aria-pressed", "false");
  webSearchToggleBtn.title = "Hệ thống hỏi đáp tài liệu chạy 100% nội bộ theo SA-CMS + Hybrid Retrieval (0% AI ngoài).";
  webSearchToggleLabel.textContent = "Nội bộ 100%";
}

function applyNetworkStatus(isOnline, notify = false, mode = "local_internal") {
  state.isOnline = Boolean(isOnline);
  if (networkStatusBadge && networkStatusLabel) {
    const isInternal = mode === "local_internal" || !state.isOnline;
    networkStatusBadge.classList.toggle("online", !isInternal);
    networkStatusBadge.classList.toggle("offline", isInternal);
    networkStatusLabel.textContent = isInternal ? "Nội bộ 100%" : "Online";
    networkStatusBadge.title = "Chế độ hỏi đáp tài liệu 100% nội bộ (SA-CMS + Hybrid Retrieval, 0% LLM bên ngoài)";
  }
  state.allowOnline = false;
  state._netInitialized = true;
  syncWebToggleUI();
}

async function checkRealNetworkStatus() {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 3500);
  try {
    const res = await fetch("/api/network/status", { signal: ctrl.signal, cache: "no-store" });
    if (!res.ok) throw new Error("net_check_failed");
    const data = await res.json();
    applyNetworkStatus(Boolean(data.online), false, data.mode || "local_internal");
  } catch {
    applyNetworkStatus(false, false, "local_internal");
  } finally {
    clearTimeout(timer);
  }
}

function initNetworkMonitor() {
  syncWebToggleUI();
  checkRealNetworkStatus();
}

// ==========================================================================
// Theme Management (Light / Dark)
// ==========================================================================
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(STORAGE_THEME_KEY, theme);
  if (theme === "dark") {
    iconSun.classList.remove("hidden");
    iconMoon.classList.add("hidden");
    themeLabel.textContent = "Sáng";
  } else {
    iconSun.classList.add("hidden");
    iconMoon.classList.remove("hidden");
    themeLabel.textContent = "Tối";
  }
}

function initTheme() {
  const saved = localStorage.getItem(STORAGE_THEME_KEY);
  if (saved === "light" || saved === "dark") {
    applyTheme(saved);
  } else {
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    applyTheme(prefersDark ? "dark" : "light");
  }
}

themeToggleBtn.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(cur === "dark" ? "light" : "dark");
});

// ==========================================================================
// Toast & Modal Helpers
// ==========================================================================
let toastTimer = null;
function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 3000);
}

function openCitationModal(cit) {
  const isWeb = cit.source_type === "web";
  if (!isWeb && cit.doc_id && window._hopeStudyStudio && typeof window._hopeStudyStudio.openSourceViewer === "function") {
    window._hopeStudyStudio.openSourceViewer(cit);
    return;
  }
  modalDocName.textContent = `[${cit.index}] ${isWeb ? "🌐 " : "📄 "}${cit.doc_name}`;
  const chunkTag = cit.chunk_id ? ` • Mã đoạn: ${cit.chunk_id}` : "";
  const relTag = cit.relevance_pct != null ? ` • Điểm xếp hạng ${cit.relevance_pct}%` : "";
  modalSection.textContent = isWeb
    ? `${cit.section} • Nguồn Web${cit.url ? " • " + cit.url : ""}`
    : `${cit.section}${cit.page_number ? " • Trang " + cit.page_number : ""}${chunkTag}${relTag}`;
  modalContent.textContent = cit.text;
  citationModal.classList.remove("hidden");
}

closeModalBtn.addEventListener("click", () => citationModal.classList.add("hidden"));
citationModal.addEventListener("click", (e) => {
  if (e.target === citationModal) citationModal.classList.add("hidden");
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    citationModal.classList.add("hidden");
    modelDropdown.classList.add("hidden");
    modelPickerBtn.setAttribute("aria-expanded", "false");
    const profileModalEl = $("profileModal");
    if (profileModalEl) profileModalEl.classList.add("hidden");
    const ragItemModalEl = $("ragItemModal");
    if (ragItemModalEl) ragItemModalEl.classList.add("hidden");
    const profileMenuEl = $("profileMenu");
    if (profileMenuEl) profileMenuEl.classList.add("hidden");
    const authUserBtnEl = $("authUserBtn");
    if (authUserBtnEl) authUserBtnEl.setAttribute("aria-expanded", "false");
  }
});

// ==========================================================================
// Sidebar Toggle (Desktop & Mobile)
// ==========================================================================
toggleSidebarBtn.addEventListener("click", () => {
  if (window.innerWidth <= 820) {
    sidebar.classList.toggle("mobile-open");
    sidebarBackdrop.classList.toggle("hidden", !sidebar.classList.contains("mobile-open"));
  } else {
    sidebar.classList.toggle("collapsed");
  }
});

sidebarBackdrop.addEventListener("click", () => {
  sidebar.classList.remove("mobile-open");
  sidebarBackdrop.classList.add("hidden");
});

// ==========================================================================
// Model Picker Dropdown
// ==========================================================================
function renderModelDropdown() {
  modelDropdown.innerHTML = "";
  const activeObj = state.modes.find((m) => m.id === state.activeMode) || state.modes[0];
  if (activeObj) {
    activeModelLabel.textContent = activeObj.name;
  }
  state.modes.forEach((m) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "model-option" + (m.id === state.activeMode ? " active" : "");
    btn.innerHTML = `
      <div class="model-opt-top">
        <span>${escapeHtml(m.name)}</span>
        <span class="model-opt-badge">${escapeHtml(m.badge)}</span>
      </div>
      <div class="model-opt-desc">${escapeHtml(m.description)}</div>
    `;
    btn.addEventListener("click", () => {
      state.activeMode = m.id;
      localStorage.setItem(STORAGE_MODE_KEY, m.id);
      renderModelDropdown();
      syncModeSwitcherUI();
      modelDropdown.classList.add("hidden");
      showToast(`Đã chuyển chế độ sang ${m.name}`);
    });
    modelDropdown.appendChild(btn);
  });
}

modelPickerBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const isHidden = modelDropdown.classList.toggle("hidden");
  modelPickerBtn.setAttribute("aria-expanded", String(!isHidden));
});

document.addEventListener("click", () => {
  modelDropdown.classList.add("hidden");
  modelPickerBtn.setAttribute("aria-expanded", "false");
});

// ==========================================================================
// Chat Sessions (Persisted in localStorage, Scoped per Account)
// ==========================================================================
function getSessionStorageKey(userObj) {
  const u = userObj !== undefined ? userObj : state.user;
  const uid = u && (u.id || u.username) ? String(u.id || u.username).trim() : "guest";
  return `${STORAGE_SESSIONS_KEY}:${uid}`;
}

function getActiveNotebookIdSafe() {
  return window._hopeStudyStudio && typeof window._hopeStudyStudio.getActiveNotebookId === "function"
    ? window._hopeStudyStudio.getActiveNotebookId() || "default"
    : "default";
}

function loadSessions() {
  try {
    const raw = localStorage.getItem(getSessionStorageKey());
    state.sessions = raw ? JSON.parse(raw) : [];
    state.sessions.forEach((s) => (s.messages || []).forEach((m) => { if (m.loading) m.loading = false; }));
  } catch {
    state.sessions = [];
  }
  const activeNb = getActiveNotebookIdSafe();
  const scoped = state.sessions.filter((s) => (s.notebookId || "default") === activeNb);
  state.activeSessionId = scoped.length > 0 ? scoped[0].id : null;
  renderHistory();
  renderActiveSession();
}

function saveSessions() {
  localStorage.setItem(getSessionStorageKey(), JSON.stringify(state.sessions.slice(0, 40)));
}

function resetChatSessionsForUser(nextUser, { clearPrevStorage = false } = {}) {
  const prevKey = getSessionStorageKey();
  if (state.abortController) {
    try { state.abortController.abort(); } catch (_) {}
  }
  if (clearPrevStorage) {
    localStorage.removeItem(prevKey);
  }
  localStorage.removeItem(STORAGE_SESSIONS_KEY);
  state.user = nextUser || null;
  state.sessions = [];
  state.activeSessionId = null;
  if (messagesList) messagesList.innerHTML = "";
  loadSessions();
}

function getActiveSession() {
  return state.sessions.find((s) => s.id === state.activeSessionId) || null;
}

function createNewSession(initialTitle = "Cuộc trò chuyện mới") {
  const activeNb =
    window._hopeStudyStudio && typeof window._hopeStudyStudio.getActiveNotebookId === "function"
      ? window._hopeStudyStudio.getActiveNotebookId()
      : "default";
  const sess = {
    id: "chat_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6),
    notebookId: activeNb || "default",
    title: initialTitle,
    createdAt: Date.now(),
    messages: [],
  };
  state.sessions.unshift(sess);
  state.activeSessionId = sess.id;
  saveSessions();
  renderHistory();
  renderActiveSession();
  return sess;
}

function renderHistory() {
  chatHistoryList.innerHTML = "";
  const activeNb =
    window._hopeStudyStudio && typeof window._hopeStudyStudio.getActiveNotebookId === "function"
      ? window._hopeStudyStudio.getActiveNotebookId()
      : "default";
  const scopedSessions = state.sessions.filter((s) => (s.notebookId || "default") === (activeNb || "default"));
  if (scopedSessions.length === 0) {
    const empty = document.createElement("div");
    empty.style.cssText = "font-size:12px;color:var(--text-muted);padding:6px;";
    empty.textContent = "Chưa có lịch sử trong sổ tay này";
    chatHistoryList.appendChild(empty);
    return;
  }

  scopedSessions.forEach((sess) => {
    const row = document.createElement("div");
    row.className = "history-item" + (sess.id === state.activeSessionId ? " active" : "");

    const titleSpan = document.createElement("span");
    titleSpan.className = "history-title";
    titleSpan.textContent = sess.title;
    row.appendChild(titleSpan);

    const delBtn = document.createElement("button");
    delBtn.className = "history-del";
    delBtn.title = "Xóa cuộc trò chuyện";
    delBtn.textContent = "×";
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      state.sessions = state.sessions.filter((s) => s.id !== sess.id);
      if (state.activeSessionId === sess.id) {
        const remainingInNb = state.sessions.filter(
          (s) => (s.notebookId || "default") === (activeNb || "default")
        );
        state.activeSessionId = remainingInNb[0]?.id || null;
      }
      saveSessions();
      renderHistory();
      renderActiveSession();
    });
    row.appendChild(delBtn);

    row.addEventListener("click", () => {
      state.activeSessionId = sess.id;
      renderHistory();
      renderActiveSession();
      if (window.innerWidth <= 820) {
        sidebar.classList.remove("mobile-open");
        sidebarBackdrop.classList.add("hidden");
      }
    });
    chatHistoryList.appendChild(row);
  });
}

newChatBtn.addEventListener("click", () => {
  if (state.isStreaming) return;
  state.activeSessionId = null;
  renderHistory();
  renderActiveSession();
  promptInput.focus();
});

// ==========================================================================
// Documents Management (Load, Toggle, Upload, Delete)
// ==========================================================================
async function fetchHealthAndDocs() {
  try {
    const [hRes, dRes] = await Promise.all([fetch("/api/health"), fetch("/api/documents")]);
    const hData = await hRes.json();
    const dData = await dRes.json();

    state.modes = hData.modes || [];
    state.documents = dData.documents || [];
    state.hasHiddenBuiltins = Boolean(dData.has_hidden_builtins);

    const gpuLabel = hData.hardware?.cuda_available
      ? hData.hardware.device_name.replace("NVIDIA GeForce ", "")
      : "CPU";
    hwStatusText.textContent = `${gpuLabel} • ${dData.total_chunks} đoạn văn`;

    if (l0BackendBadge && l0StatsText) {
      const vec = hData.storage_l0?.vector_store || {};
      const sql = hData.storage_l0?.sqlite || {};
      l0BackendBadge.textContent = vec.backend || "local";
      const vecCount = vec.indexed_passages ?? vec.count ?? 0;
      const vecDim = vec.dim ?? 384;
      const snapCount = sql.snapshots ?? 0;
      const msgCount = sql.chat_messages ?? 0;
      l0StatsText.textContent = `Vector: ${vecCount} mục (${vecDim}-d) • Snapshots: ${snapCount} • Lịch sử SQLite: ${msgCount} tin`;
    }

    renderModelDropdown();
    syncModeSwitcherUI();
    renderDocuments();
    populateSelfStudySelect();
  } catch (err) {
    hwStatusText.textContent = "Mất kết nối server";
  }
}

function updateDocumentCountersUI() {
  const enabledCount = state.documents.filter((d) => d.enabled).length;
  docCountBadge.textContent = `${enabledCount}/${state.documents.length}`;
  composerScopeInfo.textContent = `Đang tra cứu trên ${enabledCount} tài liệu • Nhấn Enter để gửi, Shift+Enter xuống dòng`;
  if (typeof window._syncRagEvalDocChecklist === "function") {
    window._syncRagEvalDocChecklist();
  }
  if (window._hopeStudyStudio && typeof window._hopeStudyStudio.syncStudioDocs === "function") {
    window._hopeStudyStudio.syncStudioDocs();
  }

  const hasUploads = state.documents.some((d) => d.category === "uploaded");
  if (onlyUploadedDocsBtn) onlyUploadedDocsBtn.classList.toggle("hidden", !hasUploads);
  if (uncheckAllDocsBtn) uncheckAllDocsBtn.classList.toggle("hidden", enabledCount === 0);
  clearAllDocsBtn.classList.toggle("hidden", state.documents.length === 0);
  restoreDocsBtn.classList.toggle("hidden", !state.hasHiddenBuiltins);
}

function renderDocuments() {
  docList.innerHTML = "";
  updateDocumentCountersUI();

  if (state.documents.length === 0) {
    const empty = document.createElement("div");
    empty.style.cssText = "font-size:12px;color:var(--text-muted);padding:8px 6px;line-height:1.5;";
    empty.textContent = "Kho tài liệu đang trống. Bấm 'Tải lên' để nạp tệp mới hoặc 'Khôi phục' tài liệu gốc.";
    docList.appendChild(empty);
    return;
  }

  state.documents.forEach((doc) => {
    const item = document.createElement("div");
    item.className = "doc-item";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = doc.enabled;
    cb.addEventListener("change", async () => {
      doc.enabled = cb.checked;
      updateDocumentCountersUI();
      await fetch(`/api/documents/${encodeURIComponent(doc.doc_id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: cb.checked }),
      });
    });

    const meta = document.createElement("div");
    meta.className = "doc-meta";
    const verTag = `v${doc.version || 1}`;
    const ssTag = doc.self_study_consolidated ? ` • Tự học: ${doc.self_study_qa_count || 0} QA` : "";
    meta.innerHTML = `
      <div class="doc-name" title="${escapeHtml(doc.name)}">${escapeHtml(doc.name)}</div>
      <div class="doc-sub">${verTag} • ${doc.num_chunks} đoạn • ${doc.category === "uploaded" ? "Tải lên" : "Sẵn có"}${ssTag}</div>
    `;

    const actionsWrap = document.createElement("div");
    actionsWrap.className = "doc-item-actions";

    const focusBtn = document.createElement("button");
    focusBtn.type = "button";
    const isFocused = window._hopeStudyStudio && window._hopeStudyStudio.getFocusDocId && window._hopeStudyStudio.getFocusDocId() === doc.doc_id;
    focusBtn.className = `doc-focus-btn${isFocused ? " active" : ""}`;
    focusBtn.title = `Focus chỉ hỏi trên tài liệu "${doc.name}" (khóa 0% rò rỉ)`;
    focusBtn.textContent = "Focus";
    focusBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (window._hopeStudyStudio && typeof window._hopeStudyStudio.focusSingleDocument === "function") {
        window._hopeStudyStudio.focusSingleDocument(doc.doc_id);
      }
    });
    actionsWrap.appendChild(focusBtn);

    if (doc.category === "uploaded") {
      const upd = document.createElement("button");
      upd.type = "button";
      upd.className = "doc-upd-btn";
      upd.title = `Cập nhật phiên bản mới cho "${doc.name}" (tự động sao lưu bản cũ)`;
      upd.innerHTML = `
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <polyline points="23 4 23 10 17 10"/>
          <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>
        </svg>
      `;
      upd.addEventListener("click", () => {
        pendingVersionDocId = doc.doc_id;
        if (versionFileInput) versionFileInput.click();
      });
      actionsWrap.appendChild(upd);
    }

    const del = document.createElement("button");
    del.type = "button";
    del.className = "doc-del-btn";
    del.title = "Xóa tài liệu khỏi kho";
    del.innerHTML = `
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <polyline points="3 6 5 6 21 6"/>
        <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>
        <path d="M10 11v6M14 11v6"/>
        <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>
      </svg>
    `;
    del.addEventListener("click", async () => {
      const ok = window.confirm(`Xóa tài liệu "${doc.name}" khỏi kho hỏi đáp?`);
      if (!ok) return;
      const res = await fetch(`/api/documents/${encodeURIComponent(doc.doc_id)}`, { method: "DELETE" });
      if (res.ok) {
        showToast(`Đã xóa "${doc.name}"`);
        await fetchHealthAndDocs();
      } else {
        showToast("Không thể xóa tài liệu này.");
      }
    });
    actionsWrap.appendChild(del);

    item.appendChild(cb);
    item.appendChild(meta);
    item.appendChild(actionsWrap);
    docList.appendChild(item);
  });
}

if (onlyUploadedDocsBtn) {
  onlyUploadedDocsBtn.addEventListener("click", async () => {
    const res = await fetch("/api/documents/batch-toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "uploads_only" }),
    });
    if (res.ok) {
      const data = await res.json();
      showToast(`Chỉ bật ${data.enabled_count} tài liệu bạn đã tải lên (đã tắt tài liệu mặc định).`);
      await fetchHealthAndDocs();
    }
  });
}

if (uncheckAllDocsBtn) {
  uncheckAllDocsBtn.addEventListener("click", async () => {
    const res = await fetch("/api/documents/batch-toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "none" }),
    });
    if (res.ok) {
      showToast("Đã bỏ chọn tất cả tài liệu. Hãy tích vào đúng file cần hỏi.");
      await fetchHealthAndDocs();
    }
  });
}

clearAllDocsBtn.addEventListener("click", async () => {
  if (state.documents.length === 0) return;
  const ok = window.confirm(`Bạn có chắc muốn xóa toàn bộ ${state.documents.length} tài liệu khỏi kho hỏi đáp?`);
  if (!ok) return;
  const res = await fetch("/api/documents", { method: "DELETE" });
  if (res.ok) {
    showToast("Đã xóa toàn bộ tài liệu khỏi kho.");
    await fetchHealthAndDocs();
  }
});

restoreDocsBtn.addEventListener("click", async () => {
  const res = await fetch("/api/documents/restore", { method: "POST" });
  if (res.ok) {
    const data = await res.json();
    showToast(`Đã khôi phục ${data.restored_count} tài liệu mặc định.`);
    await fetchHealthAndDocs();
  }
});

const SUPPORTED_UPLOAD_EXTS = new Set([".pdf", ".docx", ".doc", ".md", ".txt", ".json", ".csv"]);

function isValidUploadFile(file) {
  if (!file || !file.name) return false;
  const base = file.name.split("/").pop().split("\\").pop();
  if (!base || base.startsWith("~$") || base.startsWith(".") || base.toLowerCase() === "thumbs.db") return false;
  const dot = base.lastIndexOf(".");
  if (dot < 0) return false;
  return SUPPORTED_UPLOAD_EXTS.has(base.slice(dot).toLowerCase());
}

async function collectFilesFromDataTransfer(dataTransfer) {
  const collected = [];
  const items = dataTransfer?.items ? Array.from(dataTransfer.items) : [];
  const entries = items
    .map((it) => (typeof it.webkitGetAsEntry === "function" ? it.webkitGetAsEntry() : null))
    .filter(Boolean);

  if (entries.length > 0) {
    const readAllEntries = (dirReader) =>
      new Promise((resolve) => {
        const all = [];
        const step = () => {
          dirReader.readEntries(
            (batch) => {
              if (!batch || batch.length === 0) resolve(all);
              else {
                all.push(...batch);
                step();
              }
            },
            () => resolve(all)
          );
        };
        step();
      });

    const walk = async (entry, prefix = "") => {
      if (entry.isFile) {
        await new Promise((resolve) => {
          entry.file(
            (f) => {
              const rel = prefix ? `${prefix}/${f.name}` : f.name;
              collected.push({ file: f, relPath: rel });
              resolve();
            },
            () => resolve()
          );
        });
      } else if (entry.isDirectory) {
        const sub = await readAllEntries(entry.createReader());
        const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
        for (const child of sub) {
          await walk(child, nextPrefix);
        }
      }
    };

    for (const ent of entries) {
      await walk(ent, "");
    }
    return collected;
  }

  for (const f of Array.from(dataTransfer?.files || [])) {
    collected.push({ file: f, relPath: f.webkitRelativePath || f.name });
  }
  return collected;
}

async function handleUploadFiles(filesOrItems) {
  if (!filesOrItems || filesOrItems.length === 0) return;
  const rawList = Array.from(filesOrItems).map((item) =>
    item && item.file ? item : { file: item, relPath: item.webkitRelativePath || item.name }
  );
  const valid = rawList.filter((it) => isValidUploadFile(it.file));
  const ignoredCount = rawList.length - valid.length;
  if (valid.length === 0) {
    showToast("Không có tệp hợp lệ (.pdf, .docx, .doc, .md, .txt, .json, .csv) trong lựa chọn.");
    return;
  }

  // Batch upload (single index rebuild on server — fast & collision-free for folders of 8-20+ files)
  if (valid.length >= 2 || valid.some((v) => v.relPath.includes("/"))) {
    showToast(`Đang nạp lô ${valid.length} tài liệu (bỏ qua ${ignoredCount} tệp tạm/không hỗ trợ)...`);
    const fd = new FormData();
    valid.forEach((it) => {
      fd.append("files", it.file, it.file.name);
      fd.append("relative_paths", it.relPath);
    });
    try {
      const res = await fetch("/api/documents/upload-batch", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        showToast(`Lỗi nạp thư mục: ${data.detail || "Không thể tải lên"}`);
      } else {
        const isoMsg = data.builtins_disabled ? " • Đã tự tắt tài liệu mặc định chống nhiễu" : "";
        showToast(`Đã nạp xong ${data.uploaded_count}/${valid.length} tài liệu (${data.total_chunks} đoạn${isoMsg}).`);
        await fetchHealthAndDocs();
      }
    } catch {
      showToast("Lỗi mạng khi nạp thư mục tài liệu.");
    }
    return;
  }

  const single = valid[0];
  const fd = new FormData();
  fd.append("file", single.file);
  showToast(`Đang đưa "${single.file.name}" vào hàng đợi xử lý nền...`);
  try {
    const startRes = await fetch("/api/documents/upload-async", { method: "POST", body: fd });
    const startData = await startRes.json();
    if (!startRes.ok) {
      showToast(`Lỗi: ${startData.detail || "Không thể tải lên"}`);
      return;
    }
    const jobId = startData.job?.job_id;
    if (!jobId) {
      await fetchHealthAndDocs();
      return;
    }
    for (let attempt = 0; attempt < 300; attempt++) {
      await new Promise((r) => setTimeout(r, 400));
      const pollRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { cache: "no-store" });
      if (!pollRes.ok) break;
      const pollData = await pollRes.json();
      const job = pollData.job || {};
      const st = job.status || "running";
      if (st === "queued" || st === "running") {
        const pgInfo = job.total_pages > 1 ? ` (${job.processed_pages}/${job.total_pages} trang)` : "";
        showToast(`Đang nạp "${single.file.name}" — ${job.progress_pct || 0}%${pgInfo}...`);
        continue;
      }
      if (st === "failed" || st === "cancelled") {
        showToast(`Nạp "${single.file.name}" thất bại: ${job.error || st}`);
        return;
      }
      const doc = pollData.document;
      const warns = job.warnings || doc?.warnings || [];
      const failedPgs = job.failed_pages || [];
      if (st === "partial" || failedPgs.length > 0 || warns.length > 0) {
        showToast(
          `Đã nạp một phần "${doc?.name || single.file.name}" (${doc?.num_chunks || 0} đoạn) — Cảnh báo: ${warns[0] || `trang lỗi: ${failedPgs.join(", ")}`}`
        );
      } else {
        showToast(`Đã nạp hoàn chỉnh "${doc?.name || single.file.name}" (${doc?.num_chunks || 0} đoạn)`);
      }
      await fetchHealthAndDocs();
      return;
    }
    showToast(`Tác vụ nạp "${single.file.name}" vẫn đang chạy nền — tải lại danh sách sau giây lát.`);
  } catch {
    showToast(`Lỗi mạng khi tải "${single.file.name}"`);
  }
}

attachBtn.addEventListener("click", () => fileInput.click());
sidebarUploadBtn.addEventListener("click", () => fileInput.click());
if (sidebarFolderBtn && folderInput) {
  sidebarFolderBtn.addEventListener("click", () => folderInput.click());
  folderInput.addEventListener("change", () => {
    handleUploadFiles(folderInput.files);
    folderInput.value = "";
  });
}
fileInput.addEventListener("change", () => {
  handleUploadFiles(fileInput.files);
  fileInput.value = "";
});

// Drag & Drop across entire window (supports recursive folder drop!)
let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragDepth++;
  dropOverlay.classList.remove("hidden");
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropOverlay.classList.add("hidden");
});
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropOverlay.classList.add("hidden");
  const collected = await collectFilesFromDataTransfer(e.dataTransfer);
  if (collected.length > 0) {
    handleUploadFiles(collected);
  }
});

// ==========================================================================
// Clean Lightweight Markdown Renderer (Tables, Code Blocks, Headings, Lists)
// ==========================================================================
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatOfflineMath(expr) {
  let m = String(expr || "");
  m = m.replace(/\\(?:mathrm|text|mathbf|operatorname)\{([^}]+)\}/g, "$1");
  m = m.replace(/\\cdots|\\dots/g, "⋯").replace(/\\cdot/g, "·").replace(/\\times/g, "×");
  m = m.replace(/\\ell/g, "ℓ").replace(/\\theta/g, "θ").replace(/\\alpha/g, "α").replace(/\\beta/g, "β");
  m = m.replace(/\\gamma/g, "γ").replace(/\\lambda/g, "λ").replace(/\\Delta/g, "Δ").replace(/\\Sigma/g, "Σ");
  m = m.replace(/\\eta/g, "η").replace(/\\le\b/g, "≤").replace(/\\ge\b/g, "≥").replace(/\\approx/g, "≈").replace(/\\in\b/g, "∈");
  m = m.replace(/\^\{([^}]+)\}/g, "<sup>$1</sup>").replace(/_\{([^}]+)\}/g, "<sub>$1</sub>");
  m = m.replace(/\^([a-zA-Z0-9])/g, "<sup>$1</sup>").replace(/_([a-zA-Z0-9])/g, "<sub>$1</sub>");
  return `<span class="inline-math">${m}</span>`;
}

function renderInlineMarkdown(text) {
  let s = escapeHtml(text);
  // Inline code (protect code spans first)
  const codeHolders = [];
  s = s.replace(/`([^`]+)`/g, (_, inner) => {
    const idx = codeHolders.length;
    codeHolders.push(`<code>${inner}</code>`);
    return `@@ICODE_${idx}@@`;
  });
  // Clean offline inline LaTeX ($...$ and stray $$)
  s = s.replace(/\$\$([^$]+)\$\$/g, (_, expr) => formatOfflineMath(expr));
  s = s.replace(/\$([^$\n]{1,140})\$/g, (_, expr) => formatOfflineMath(expr));
  s = s.replace(/\$\$/g, "");
  // Bold + italic
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  // Restore code spans
  s = s.replace(/@@ICODE_(\d+)@@/g, (_, i) => codeHolders[Number(i)] || "");
  return s;
}

function renderMarkdown(md) {
  if (!md) return "";
  const codeBlocks = [];
  let text = md.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code>${escapeHtml(code.trimEnd())}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });

  const lines = text.split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Code block placeholder
    const cbMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
    if (cbMatch) {
      out.push(codeBlocks[Number(cbMatch[1])]);
      i++;
      continue;
    }

    // Horizontal rule
    if (/^---+$/.test(trimmed)) {
      out.push("<hr />");
      i++;
      continue;
    }

    // Headings (H1–H4)
    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      out.push(`<h${lvl}>${renderInlineMarkdown(hMatch[2])}</h${lvl}>`);
      i++;
      continue;
    }

    // Blockquote
    if (trimmed.startsWith(">")) {
      const bqLines = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        bqLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      out.push(`<blockquote>${renderInlineMarkdown(bqLines.join(" "))}</blockquote>`);
      continue;
    }

    // Markdown Table
    if (trimmed.startsWith("|") && i + 1 < lines.length && lines[i + 1].trim().startsWith("|") && lines[i + 1].includes("---")) {
      const headers = trimmed.split("|").slice(1, -1).map((c) => c.trim());
      i += 2; // skip header + separator
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        rows.push(lines[i].trim().split("|").slice(1, -1).map((c) => c.trim()));
        i++;
      }
      const thHtml = headers.map((h) => `<th>${renderInlineMarkdown(h)}</th>`).join("");
      const trHtml = rows
        .map((r) => `<tr>${r.map((c) => `<td>${renderInlineMarkdown(c)}</td>`).join("")}</tr>`)
        .join("");
      out.push(`<div class="table-wrap"><table><thead><tr>${thHtml}</tr></thead><tbody>${trHtml}</tbody></table></div>`);
      continue;
    }

    // Unordered list
    if (/^[-*•]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInlineMarkdown(lines[i].trim().replace(/^[-*•]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInlineMarkdown(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    // Paragraph
    const pLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith("#") &&
      !lines[i].trim().startsWith(">") &&
      !lines[i].trim().startsWith("|") &&
      !/^[-*•]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      !/^---+$/.test(lines[i].trim())
    ) {
      pLines.push(lines[i].trim());
      i++;
    }
    if (pLines.length === 0 && i < lines.length) {
      // Safeguard: always consume unmatched delimiter lines (e.g. partial '###' or single '|') so loop never hangs
      pLines.push(lines[i].trim());
      i++;
    }
    out.push(`<p>${renderInlineMarkdown(pLines.join(" "))}</p>`);
  }

  return out.join("");
}

// ==========================================================================
// Rendering Messages
// ==========================================================================
function renderActiveSession() {
  const sess = getActiveSession();
  messagesList.innerHTML = "";

  if (!sess || sess.messages.length === 0) {
    welcomeHero.classList.remove("hidden");
    messagesList.classList.add("hidden");
    return;
  }

  welcomeHero.classList.add("hidden");
  messagesList.classList.remove("hidden");

  sess.messages.forEach((msg, idx) => {
    messagesList.appendChild(createMessageNode(msg, idx));
  });
  scrollToBottom();
}

function createMessageNode(msg, msgIdx) {
  const row = document.createElement("div");
  row.className = `msg-row ${msg.role}`;

  if (msg.role === "user") {
    const bubble = document.createElement("div");
    bubble.className = "user-bubble";
    bubble.textContent = msg.content;
    row.appendChild(bubble);
    return row;
  }

  const avatar = document.createElement("div");
  avatar.className = "assistant-avatar";
  avatar.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>`;

  const body = document.createElement("div");
  body.className = "assistant-body";

  const mdDiv = document.createElement("div");
  mdDiv.className = "md-content";
  if (msg.loading) {
    mdDiv.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;
  } else {
    mdDiv.innerHTML = renderMarkdown(msg.content);
  }
  body.appendChild(mdDiv);

  // Inline Interactive NotebookLM Mind Map Canvas (when AI draws a mindmap in chat!)
  if (msg.mindmap && Array.isArray(msg.mindmap.nodes) && msg.mindmap.nodes.length > 0 && window.HopeMindmapCanvas) {
    const mmHost = document.createElement("div");
    mmHost.className = "inline-mindmap-host";
    body.appendChild(mmHost);
    window.HopeMindmapCanvas.mount(mmHost, msg.mindmap, {
      mode: "inline",
      height: 410,
      onNodeClick: (node, askPrompt) => {
        if (!askPrompt || state.isStreaming) return;
        const scopedId = node && node.doc_id && node.doc_id !== "__multi__" ? node.doc_id : "";
        sendPrompt(askPrompt, scopedId ? { activeDocIds: [scopedId] } : {});
      },
      onOpenStudio: (mmData) => {
        if (window._hopeStudyStudio && typeof window._hopeStudyStudio.showMindmap === "function") {
          window._hopeStudyStudio.showMindmap(mmData);
        }
      },
    });
  }

  // Inline Gate Activation bar (RQ2) under each assistant reply
  if (msg.gate_activations) {
    const g = msg.gate_activations;
    const p1 = g.g1_paragraph_pct ?? Math.round((Number(g.g1_segment) || 0) * 1000) / 10;
    const p2 = g.g2_section_pct ?? Math.round((Number(g.g2_section) || 0) * 1000) / 10;
    const p3 = g.g3_document_pct ?? Math.round((Number(g.g3_document) || 0) * 1000) / 10;
    const gBar = document.createElement("div");
    gBar.className = "inline-gate-pill";
    gBar.innerHTML = `
      <span><i class="gate-dot g1"></i>Mức 1 (Đoạn): <b>${p1}%</b></span>
      <span><i class="gate-dot g2"></i>Mức 2 (Mục): <b>${p2}%</b></span>
      <span><i class="gate-dot g3"></i>Mức 3 (Tài liệu): <b>${p3}%</b></span>
    `;
    body.appendChild(gBar);
  }

  // Citations chips
  if (msg.citations && msg.citations.length > 0) {
    const bar = document.createElement("div");
    bar.className = "citations-bar";
    msg.citations.forEach((cit) => {
      const chip = document.createElement("button");
      chip.type = "button";
      const isWeb = cit.source_type === "web";
      chip.className = "citation-chip";
      chip.innerHTML = `
        <span class="cit-num">[${escapeHtml(String(cit.index ?? ""))}]</span>
        <span class="cit-source-tag ${isWeb ? "web" : "local"}">${isWeb ? "Web" : "Tài liệu"}</span>
        <span class="cit-label">${escapeHtml(cit.section)}</span>
      `;
      const relSuffix = cit.relevance_pct != null ? ` (${cit.relevance_pct}%)` : "";
      chip.title = isWeb
        ? `Nguồn Web: ${cit.doc_name} — ${cit.section}`
        : `Tài liệu: ${cit.doc_name} — ${cit.section}${cit.chunk_id ? " • Mã đoạn: " + cit.chunk_id : ""}${relSuffix}`;
      chip.addEventListener("click", () => openCitationModal(cit));
      bar.appendChild(chip);
    });
    body.appendChild(bar);
  }

  // NotebookLM-style Verified Follow-up Suggestion Chips (100% Zero-LLM, active-scope verified)
  if (!msg.loading && Array.isArray(msg.followup_suggestions) && msg.followup_suggestions.length > 0) {
    const fuBar = document.createElement("div");
    fuBar.className = "followup-chips-bar";
    fuBar.setAttribute("aria-label", "Gợi ý câu hỏi tiếp theo");
    msg.followup_suggestions.slice(0, 3).forEach((item) => {
      const qTxt = typeof item === "string" ? item : item?.question;
      if (!qTxt) return;
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "followup-chip";
      chip.textContent = qTxt;
      chip.title = "Bấm để hỏi tiếp (đã xác minh có căn cứ trong tài liệu đang bật)";
      chip.addEventListener("click", () => {
        if (!state.isStreaming) sendPrompt(qTxt);
      });
      fuBar.appendChild(chip);
    });
    if (fuBar.childNodes.length > 0) {
      body.appendChild(fuBar);
    }
  }

  // Footer actions (Copy, Regenerate, Telemetry)
  if (!msg.loading && msg.content) {
    const actions = document.createElement("div");
    actions.className = "msg-actions";

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "msg-action-btn";
    copyBtn.textContent = "Sao chép";
    copyBtn.addEventListener("click", () => {
      navigator.clipboard?.writeText(msg.content);
      showToast("Đã sao chép câu trả lời");
    });
    actions.appendChild(copyBtn);

    const pinBtn = document.createElement("button");
    pinBtn.type = "button";
    pinBtn.className = "msg-action-btn";
    pinBtn.textContent = "Ghim";
    pinBtn.title = "Ghim câu trả lời này vào Ghi chú của sổ tay";
    pinBtn.addEventListener("click", () => {
      const sess = getActiveSession();
      const prevUser = msgIdx > 0 && sess ? sess.messages[msgIdx - 1] : null;
      const qTitle = (prevUser && prevUser.role === "user" ? prevUser.content : msg.content).slice(0, 96);
      if (window._hopeStudyStudio && typeof window._hopeStudyStudio.pinNote === "function") {
        window._hopeStudyStudio.pinNote({
          title: qTitle,
          content: msg.content,
          note_type: "answer_note",
          source_query: prevUser && prevUser.role === "user" ? prevUser.content : "",
          citations: msg.citations || [],
        });
      }
    });
    actions.appendChild(pinBtn);

    if (msgIdx > 0) {
      const regenBtn = document.createElement("button");
      regenBtn.type = "button";
      regenBtn.className = "msg-action-btn";
      regenBtn.textContent = "Tạo lại";
      regenBtn.addEventListener("click", () => {
        const sess = getActiveSession();
        const prevUser = sess?.messages[msgIdx - 1];
        if (prevUser && prevUser.role === "user" && !state.isStreaming) {
          sess.messages = sess.messages.slice(0, msgIdx);
          saveSessions();
          renderActiveSession();
          streamAnswer(prevUser.content, sess);
        }
      });
      actions.appendChild(regenBtn);
    }

    if (msg.telemetry) {
      const tag = document.createElement("span");
      tag.className = "telemetry-tag";
      const t = msg.telemetry;
      if (t.cms_stream_ppl) {
        tag.textContent = `${t.engine} • CMS PPL: ${t.cms_stream_ppl} • ${t.latency_sec}s`;
      } else {
        tag.textContent = `${t.engine || "CMS-RAG"} • ${t.latency_sec ?? 0}s`;
      }
      actions.appendChild(tag);
    }

    body.appendChild(actions);
  }

  row.appendChild(avatar);
  row.appendChild(body);
  return row;
}

function scrollToBottom() {
  chatViewport.scrollTop = chatViewport.scrollHeight;
}

// ==========================================================================
// Streaming Q&A Request
// ==========================================================================
function setStreamingUI(streaming) {
  state.isStreaming = streaming;
  sendIcon.classList.toggle("hidden", streaming);
  stopIcon.classList.toggle("hidden", !streaming);
  sendBtn.disabled = streaming ? false : !promptInput.value.trim();
  sendBtn.title = streaming ? "Dừng tạo" : "Gửi câu hỏi";
}

async function sendPrompt(text, opts = {}) {
  const query = text.trim();
  if (!query || state.isStreaming) return;

  let sess = getActiveSession();
  if (!sess) {
    sess = createNewSession(query.slice(0, 48));
  } else if (sess.messages.length === 0) {
    sess.title = query.slice(0, 48);
  }

  sess.messages.push({ role: "user", content: query });
  saveSessions();
  renderHistory();
  renderActiveSession();

  promptInput.value = "";
  autoResizeTextarea();
  await streamAnswer(query, sess, opts);
}

async function streamAnswer(query, sess, opts = {}) {
  const targetSessionId = sess.id;
  const assistantMsg = {
    role: "assistant",
    content: "",
    citations: [],
    mindmap: null,
    followup_suggestions: [],
    telemetry: null,
    gate_activations: null,
    loading: true,
  };
  sess.messages.push(assistantMsg);
  const targetMsgIdx = sess.messages.length - 1;
  if (state.activeSessionId === targetSessionId) {
    renderActiveSession();
  }

  setStreamingUI(true);
  state.abortController = new AbortController();

  const activeDocIds =
    Array.isArray(opts.activeDocIds) && opts.activeDocIds.length > 0
      ? opts.activeDocIds
      : state.documents.filter((d) => d.enabled).map((d) => d.doc_id);
  const priorChatMessages = (sess.messages || [])
    .slice(0, -2)
    .slice(-30)
    .filter((m) => m && m.content)
    .map((m) => ({
      role: m.role,
      content: m.content,
      citations: m.citations || [],
      telemetry: m.telemetry || {},
    }));

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortController.signal,
      body: JSON.stringify({
        query,
        mode: state.activeMode,
        top_k: 5,
        active_doc_ids: activeDocIds,
        allow_online: false,
        use_hybrid_retrieval: true,
        conversation_id: sess.id,
        notebook_id:
          (window._hopeStudyStudio && typeof window._hopeStudyStudio.getActiveNotebookId === "function"
            ? window._hopeStudyStudio.getActiveNotebookId()
            : "default") || "default",
        chat_messages: priorChatMessages,
        ui_context: {
          selected_text: (window.getSelection?.()?.toString() || "").trim().slice(0, 300),
          active_doc_id: activeDocIds.length === 1 ? activeDocIds[0] : "",
        },
      }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const msgNodes = messagesList.querySelectorAll(".msg-row.assistant");
    const activeRow = state.activeSessionId === targetSessionId ? (msgNodes[msgNodes.length - 1] || null) : null;
    const liveMd = activeRow?.querySelector(".md-content");
    let rafPending = false;
    const scheduleRender = () => {
      if (rafPending || state.activeSessionId !== targetSessionId) return;
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        if (state.activeSessionId !== targetSessionId) return;
        const rowsNow = messagesList.querySelectorAll(".msg-row.assistant");
        const targetMd =
          liveMd && liveMd.isConnected
            ? liveMd
            : rowsNow[rowsNow.length - 1]?.querySelector(".md-content");
        if (!targetMd) return;
        targetMd.innerHTML = renderMarkdown(assistantMsg.content);
        scrollToBottom();
      });
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const events = buffer.split(/\r?\n\r?\n/);
      buffer = events.pop() || "";

      for (const rawEvt of events) {
        const evt = rawEvt.trim();
        if (!evt.startsWith("data:")) continue;
        const payload = JSON.parse(evt.slice(5).trim());
        if (payload.type === "error") {
          throw new Error(payload.detail || "Lỗi từ máy chủ");
        } else if (payload.type === "meta") {
          assistantMsg.citations = payload.citations || [];
          assistantMsg.telemetry = payload.telemetry || null;
          assistantMsg.mindmap = payload.mindmap || null;
          assistantMsg.followup_suggestions = payload.followup_suggestions || [];
          assistantMsg.gate_activations = payload.gate_activations || null;
          assistantMsg.loading = false;
          if (payload.gate_activations && state.activeSessionId === targetSessionId) {
            renderGateVisualizer(payload.gate_activations);
          }
          if (
            payload.mindmap &&
            state.activeSessionId === targetSessionId &&
            window._hopeStudyStudio &&
            typeof window._hopeStudyStudio.syncMindmapFromChat === "function"
          ) {
            window._hopeStudyStudio.syncMindmapFromChat(payload.mindmap);
          }
        } else if (payload.type === "delta") {
          assistantMsg.loading = false;
          assistantMsg.content += payload.content;
          scheduleRender();
        }
      }
    }
  } catch (err) {
    assistantMsg.loading = false;
    if (err.name === "AbortError") {
      assistantMsg.content += "\n\n*(Đã dừng tạo phản hồi.)*";
    } else {
      assistantMsg.content = `Đã xảy ra lỗi khi truy vấn: \`${err.message}\``;
    }
  } finally {
    assistantMsg.loading = false;
    state.abortController = null;
    setStreamingUI(false);
    if (state.sessions.some((s) => s.id === targetSessionId)) {
      saveSessions();
    }
    if (state.activeSessionId === targetSessionId) {
      const rows = messagesList.querySelectorAll(".msg-row.assistant");
      const lastRow = rows[rows.length - 1];
      if (lastRow && lastRow.parentNode) {
        lastRow.replaceWith(createMessageNode(assistantMsg, targetMsgIdx));
        scrollToBottom();
      } else {
        renderActiveSession();
      }
    }
  }
}

// ==========================================================================
// Composer & Suggestion Events
// ==========================================================================
let _lastPromptLen = 0;
function autoResizeTextarea() {
  const val = promptInput.value;
  if (!state.isStreaming) {
    sendBtn.disabled = !val.trim();
  }
  // Avoid forced layout reflow on every single character when text stays short
  if (val.length < 48 && !val.includes("\n") && _lastPromptLen < 48) {
    _lastPromptLen = val.length;
    if (val.length === 0) promptInput.style.height = "auto";
    return;
  }
  _lastPromptLen = val.length;
  promptInput.style.height = "auto";
  promptInput.style.height = Math.min(promptInput.scrollHeight, 170) + "px";
}

promptInput.addEventListener("input", autoResizeTextarea);

promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!state.isStreaming && promptInput.value.trim()) {
      sendPrompt(promptInput.value);
    }
  }
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  if (state.isStreaming && state.abortController) {
    state.abortController.abort();
    return;
  }
  sendPrompt(promptInput.value);
});

document.querySelectorAll(".suggestion-card").forEach((card) => {
  card.addEventListener("click", () => {
    const prompt = card.getAttribute("data-prompt");
    if (prompt) sendPrompt(prompt);
  });
});

const drawMindmapChatBtn = document.getElementById("drawMindmapChatBtn");
if (drawMindmapChatBtn) {
  drawMindmapChatBtn.addEventListener("click", () => {
    const enabledCount = state.documents.filter((d) => d.enabled).length;
    if (enabledCount === 0) {
      showToast("Hãy bật hoặc tải lên ít nhất 1 tài liệu ở cột Nguồn để vẽ sơ đồ tư duy.");
      return;
    }
    const prompt =
      enabledCount === 1
        ? "Vẽ sơ đồ tư duy chi tiết cho tài liệu đang bật"
        : "Vẽ sơ đồ tư duy tổng hợp các tài liệu đang bật";
    sendPrompt(prompt);
  });
}

// ==========================================================================
// SA-CMS Inspector: Gate Visualizer (RQ2), Mode Switcher (RQ3), Self-Study QA
// ==========================================================================
const MODE_LABELS = {
  pure_sa_cms: "Pure SA-CMS Memory",
  hybrid_sa_cms: "Hybrid SA-CMS + RAG",
};

function syncModeSwitcherUI() {
  const effective = state.activeMode === "pure_sa_cms" ? "pure_sa_cms" : "hybrid_sa_cms";
  if (inspectorModeTag) {
    inspectorModeTag.textContent = MODE_LABELS[effective] || effective;
  }
  if (!rq3ModeSwitcher) return;
  rq3ModeSwitcher.querySelectorAll(".rq3-mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-mode") === effective);
  });
}

if (rq3ModeSwitcher) {
  rq3ModeSwitcher.querySelectorAll(".rq3-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = btn.getAttribute("data-mode");
      if (!m) return;
      state.activeMode = m;
      localStorage.setItem(STORAGE_MODE_KEY, m);
      syncModeSwitcherUI();
      renderModelDropdown();
      showToast(`Đã chuyển chế độ RQ3 sang ${MODE_LABELS[m] || m}`);
    });
  });
}

if (toggleInspectorBtn && inspectorPanel) {
  toggleInspectorBtn.addEventListener("click", () => {
    if (window.innerWidth <= 1260) {
      inspectorPanel.classList.toggle("force-open");
    } else {
      inspectorPanel.classList.toggle("collapsed");
    }
  });
}

if (closeInspectorMobileBtn && inspectorPanel) {
  closeInspectorMobileBtn.addEventListener("click", () => {
    inspectorPanel.classList.remove("force-open");
  });
}

function renderGateVisualizer(g) {
  if (!g || !gateBar1) return;
  state.lastGates = g;
  const g1 = Number(g.g1_paragraph_pct ?? Math.round((Number(g.g1_segment) || 0) * 1000) / 10);
  const g2 = Number(g.g2_section_pct ?? Math.round((Number(g.g2_section) || 0) * 1000) / 10);
  const g3 = Number(g.g3_document_pct ?? Math.round((Number(g.g3_document) || 0) * 1000) / 10);

  gateBar1.style.width = `${g1}%`;
  gateBar2.style.width = `${g2}%`;
  gateBar3.style.width = `${g3}%`;
  gateVal1.textContent = `${g1}%`;
  gateVal2.textContent = `${g2}%`;
  gateVal3.textContent = `${g3}%`;

  const m0On = Boolean(g.m0_evidence_active ?? g.m0_evidence_used);
  const m0Pct = g.m0_top_relevance_pct ?? 0;
  if (m0On) {
    gateM0Badge.textContent = `Mức 0: Bật (${m0Pct}%)`;
  } else {
    gateM0Badge.textContent = "Mức 0: Tắt";
  }

  if (g.source === "struct_hope_sft_tensors") {
    const lssVal = g.lss_context != null ? Number(g.lss_context).toFixed(3) : "—";
    const mf = g.m_fast_norm != null ? Number(g.m_fast_norm).toFixed(2) : "—";
    const ms = g.m_slow_norm != null ? Number(g.m_slow_norm).toFixed(2) : "—";
    const nMs = g.neural_ms != null ? `${Number(g.neural_ms).toFixed(1)}ms` : "";
    gateInsightText.textContent =
      `Tensor thật Struct-HOPE 15.16M (${g.device || "CPU"} ${nMs}) • LSS=${lssVal} • ‖M_fast‖=${mf} • ‖M_slow‖=${ms} • ST-CMS trigger Mid=${g.trig_mid_layers ?? 0}/6, Low=${g.trig_low_layers ?? 0}/6.`;
  } else if (g.insight) {
    gateInsightText.textContent = g.insight;
  } else if (g3 >= g1 && g3 >= g2) {
    gateInsightText.textContent = `Cổng Mức 3 (g₃ = ${g3}%) chiếm ưu thế → truy vấn thiên về tổng hợp toàn tài liệu.`;
  } else if (g2 >= g1 && g2 >= g3) {
    gateInsightText.textContent = `Cổng Mức 2 (g₂ = ${g2}%) chiếm ưu thế → truy vấn tập trung ở cấp Mục / Bảng / Phương pháp.`;
  } else {
    gateInsightText.textContent = `Cổng Mức 1 (g₁ = ${g1}%) & trích xuất cục bộ chiếm ưu thế → truy vấn hỏi chi tiết cụ thể.`;
  }
}

function populateSelfStudySelect() {
  if (!selfStudyDocSelect) return;
  const prev = state.selfStudyDocId;
  selfStudyDocSelect.innerHTML = "";
  if (state.documents.length === 0) {
    selfStudyDocSelect.innerHTML = `<option value="">Chưa có tài liệu</option>`;
    selfStudyList.innerHTML = `<div class="self-study-empty">Tải lên tài liệu để xem Self-Study QA Log.</div>`;
    selfStudySecCount.textContent = "0 mục";
    return;
  }
  state.documents.forEach((doc) => {
    const opt = document.createElement("option");
    opt.value = doc.doc_id;
    opt.textContent = doc.name;
    selfStudyDocSelect.appendChild(opt);
  });
  const targetId = state.documents.some((d) => d.doc_id === prev) ? prev : state.documents[0].doc_id;
  selfStudyDocSelect.value = targetId;
  state.selfStudyDocId = targetId;
  loadSelfStudyForDoc(targetId);
}

async function loadSelfStudyForDoc(docId) {
  if (!docId || !selfStudyList) return;
  selfStudyList.innerHTML = `<div class="self-study-empty">Đang tải câu hỏi tự sinh...</div>`;
  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/self-study`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    selfStudySecCount.textContent = `${data.total_sections || 0} mục`;
    selfStudyList.innerHTML = "";
    if (!data.sections || data.sections.length === 0) {
      selfStudyList.innerHTML = `<div class="self-study-empty">Tài liệu chưa có mục cấu trúc nào.</div>`;
      return;
    }
    data.sections.forEach((sec, idx) => {
      const wrap = document.createElement("div");
      wrap.className = "ss-section-item";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ss-section-btn";
      btn.innerHTML = `<span>${sec.section_index}. ${escapeHtml(sec.section_title)}</span><span>(${sec.qa_pairs.length} QA)</span>`;

      const qaBody = document.createElement("div");
      qaBody.className = "ss-qa-body" + (idx === 0 ? "" : " hidden");
      sec.qa_pairs.forEach((qa) => {
        const item = document.createElement("div");
        item.className = "ss-qa-item";
        const isLow = qa.quality_flag !== "ok";
        item.innerHTML = `
          <div class="ss-qa-head">
            <span class="ss-lvl-badge">${escapeHtml(qa.level_label)}</span>
            <span class="ss-qual-badge ${isLow ? "low" : ""}">Chất lượng: ${qa.quality_pct}%${isLow ? " • Cảnh báo" : ""}</span>
          </div>
          <div class="ss-qa-q">Q: ${escapeHtml(qa.question)}</div>
          <div class="ss-qa-a">A: ${escapeHtml(qa.answer)}</div>
        `;
        qaBody.appendChild(item);
      });

      btn.addEventListener("click", () => qaBody.classList.toggle("hidden"));
      wrap.appendChild(btn);
      wrap.appendChild(qaBody);
      selfStudyList.appendChild(wrap);
    });
  } catch (err) {
    selfStudyList.innerHTML = `<div class="self-study-empty">Không tải được Self-Study QA: ${escapeHtml(err.message)}</div>`;
  }
}

if (selfStudyDocSelect) {
  selfStudyDocSelect.addEventListener("change", () => {
    state.selfStudyDocId = selfStudyDocSelect.value;
    loadSelfStudyForDoc(state.selfStudyDocId);
  });
}

if (consolidateSelfStudyBtn) {
  consolidateSelfStudyBtn.addEventListener("click", async () => {
    const docId = state.selfStudyDocId;
    if (!docId) {
      showToast("Vui lòng chọn một tài liệu để củng cố bộ nhớ.");
      return;
    }
    consolidateSelfStudyBtn.disabled = true;
    showToast("Đang củng cố câu hỏi tự sinh vào bộ nhớ SA-CMS...");
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/self-study/consolidate`, {
        method: "POST",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      showToast(`Đã củng cố ${data.consolidated_qa_count} cặp QA vào bộ nhớ SA-CMS cho "${data.doc_name}"`);
      await fetchHealthAndDocs();
    } catch (err) {
      showToast(`Lỗi củng cố bộ nhớ: ${err.message}`);
    } finally {
      consolidateSelfStudyBtn.disabled = false;
    }
  });
}

if (versionFileInput) {
  versionFileInput.addEventListener("change", async () => {
    const file = versionFileInput.files && versionFileInput.files[0];
    const docId = pendingVersionDocId;
    versionFileInput.value = "";
    pendingVersionDocId = null;
    if (!file || !docId) return;

    const fd = new FormData();
    fd.append("file", file);
    showToast(`Đang cập nhật phiên bản mới từ "${file.name}"...`);
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/update-version`, {
        method: "POST",
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      showToast(`Đã cập nhật "${data.document.name}" lên v${data.document.version} (đã sao lưu bản cũ)`);
      await fetchHealthAndDocs();
      await fetchSnapshots();
    } catch (err) {
      showToast(`Lỗi cập nhật phiên bản: ${err.message}`);
    }
  });
}

async function fetchSnapshots() {
  if (!snapshotList) return;
  try {
    const res = await fetch("/api/snapshots?limit=20");
    if (!res.ok) return;
    const data = await res.json();
    const snaps = (data.snapshots || []).filter((s) => s.mem_path);
    snapshotList.innerHTML = "";
    if (snaps.length === 0) {
      snapshotList.innerHTML = `<div class="self-study-empty">Chưa có bản sao lưu bộ nhớ nào. Bấm "Sao lưu" để tạo snapshot.</div>`;
      return;
    }
    snaps.forEach((s) => {
      const row = document.createElement("div");
      row.className = "snapshot-item";
      const dt = new Date((s.created_at || 0) * 1000).toLocaleString("vi-VN", {
        hour: "2-digit",
        minute: "2-digit",
        day: "2-digit",
        month: "2-digit",
      });
      row.innerHTML = `
        <div class="snapshot-meta">
          <div class="snapshot-title" title="${escapeHtml(s.doc_name)}">${escapeHtml(s.doc_name)}</div>
          <div class="snapshot-sub">v${s.version} • ${dt}${s.note ? " • " + escapeHtml(s.note) : ""}</div>
        </div>
        <div class="snapshot-actions">
          <button type="button" class="mini-action-btn snap-restore-btn" title="Khôi phục trạng thái bộ nhớ này">Khôi phục</button>
          <button type="button" class="mini-action-btn danger-btn snap-del-btn" title="Xóa bản sao lưu">Xóa</button>
        </div>
      `;
      row.querySelector(".snap-restore-btn").addEventListener("click", async () => {
        const ok = window.confirm(`Khôi phục kho tài liệu & bộ nhớ SA-CMS về bản sao lưu "${s.doc_name}" (${dt})?`);
        if (!ok) return;
        showToast("Đang khôi phục trạng thái bộ nhớ SA-CMS...");
        try {
          const r = await fetch(`/api/snapshots/${encodeURIComponent(s.snapshot_id)}/restore`, { method: "POST" });
          const rData = await r.json();
          if (!r.ok) throw new Error(rData.detail || `HTTP ${r.status}`);
          showToast(`Đã khôi phục ${rData.restored_documents} tài liệu (${rData.restored_chunks} đoạn)`);
          await fetchHealthAndDocs();
        } catch (err) {
          showToast(`Lỗi khôi phục: ${err.message}`);
        }
      });
      row.querySelector(".snap-del-btn").addEventListener("click", async () => {
        const r = await fetch(`/api/snapshots/${encodeURIComponent(s.snapshot_id)}`, { method: "DELETE" });
        if (r.ok) {
          showToast("Đã xóa bản sao lưu.");
          await fetchSnapshots();
        }
      });
      snapshotList.appendChild(row);
    });
  } catch {
    // ignore transient errors
  }
}

if (backupMemoryBtn) {
  backupMemoryBtn.addEventListener("click", async () => {
    backupMemoryBtn.disabled = true;
    showToast("Đang sao lưu trạng thái bộ nhớ SA-CMS...");
    try {
      const res = await fetch("/api/snapshots/backup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note: "" }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      showToast(`Đã sao lưu bộ nhớ (${data.backup_info.doc_count} tài liệu, ${data.backup_info.chunk_count} đoạn)`);
      await fetchSnapshots();
    } catch (err) {
      showToast(`Lỗi sao lưu: ${err.message}`);
    } finally {
      backupMemoryBtn.disabled = false;
    }
  });
}

// ==========================================================================
// Live Comparison Dashboard: BaselineHOPE vs StructHOPE (100% Real Data)
// ==========================================================================
const viewSwitcher = $("viewSwitcher");
const benchmarkView = $("benchmarkView");
const benchTabPulse = $("benchTabPulse");
const benchLivePill = $("benchLivePill");
const benchUpdatedAt = $("benchUpdatedAt");
const benchRefreshBtn = $("benchRefreshBtn");
const benchAutoRefresh = $("benchAutoRefresh");
const pplScaleLogBtn = $("pplScaleLogBtn");
const pplScaleLinearBtn = $("pplScaleLinearBtn");
const chartValPpl = $("chartValPpl");
const chartTrainLoss = $("chartTrainLoss");
const chartTooltip = $("chartTooltip");
const benchMilestonesBody = $("benchMilestonesBody");
const benchMilestoneCount = $("benchMilestoneCount");
const benchAblationGrid = $("benchAblationGrid");

function setActiveView(view) {
  const target = view === "benchmark" ? "benchmark" : "chat";
  state.activeView = target;
  const isChat = target === "chat";
  const isBench = target === "benchmark";
  document.querySelector(".app-shell")?.classList.toggle("bench-active", !isChat);
  chatViewport.classList.toggle("hidden", !isChat);
  document.querySelector(".composer-wrap")?.classList.toggle("hidden", !isChat);
  if (benchmarkView) benchmarkView.classList.toggle("hidden", !isBench);
  if (viewSwitcher) {
    viewSwitcher.querySelectorAll(".view-tab-btn").forEach((btn) => {
      const active = btn.getAttribute("data-view") === view;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
  }
  if (isBench) {
    fetchBenchmarkCompare();
    if (typeof window._refreshRagEvalMeta === "function") {
      window._refreshRagEvalMeta();
    }
  }
}

if (viewSwitcher) {
  viewSwitcher.querySelectorAll(".view-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const v = btn.getAttribute("data-view");
      if (v) setActiveView(v);
    });
  });
}

function formatEta(sec) {
  if (!sec || sec <= 0) return "Hoàn tất";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return h > 0 ? `~${h}g ${m}p` : `~${m} phút`;
}

function statusBadgeMeta(st) {
  if (st === "completed") return { label: "Hoàn tất 100%", cls: "ok" };
  if (st === "running") return { label: "LIVE • Đang train", cls: "live" };
  if (st === "paused") return { label: "Tạm dừng", cls: "warn" };
  return { label: "Chưa chạy", cls: "" };
}

function renderDualSvgChart(hostEl, seriesBase, seriesStruct, opts) {
  if (!hostEl) return;
  const allPts = [...seriesBase, ...seriesStruct];
  if (allPts.length === 0) {
    hostEl.innerHTML = `<div class="self-study-empty" style="padding:40px 0;text-align:center;">Chưa có dữ liệu log thực tế.</div>`;
    return;
  }

  const W = 600, H = 260;
  const pad = { top: 16, right: 18, bottom: 30, left: 50 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxX = Math.max(100, ...allPts.map((p) => p.x));
  const rawYs = allPts.map((p) => p.y).filter((v) => Number.isFinite(v) && v > 0);
  const useLog = Boolean(opts.logScale);
  const yTransform = (v) => (useLog ? Math.log10(Math.max(1, v)) : v);
  const tyVals = rawYs.map(yTransform);
  const minTY = Math.min(...tyVals);
  const maxTY = Math.max(...tyVals);
  const spanTY = Math.max(1e-6, maxTY - minTY);
  const padMinTY = minTY - spanTY * 0.06;
  const padMaxTY = maxTY + spanTY * 0.08;

  const sx = (x) => pad.left + (x / maxX) * plotW;
  const sy = (y) => pad.top + plotH - ((yTransform(y) - padMinTY) / Math.max(1e-6, padMaxTY - padMinTY)) * plotH;

  const buildPath = (pts) =>
    pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");

  const buildArea = (pts) => {
    if (pts.length < 2) return "";
    const baseY = (pad.top + plotH).toFixed(1);
    return `${buildPath(pts)} L${sx(pts[pts.length - 1].x).toFixed(1)},${baseY} L${sx(pts[0].x).toFixed(1)},${baseY} Z`;
  };

  const yTicks = 4;
  let gridHtml = "";
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const ty = padMinTY + frac * (padMaxTY - padMinTY);
    const val = useLog ? Math.pow(10, ty) : ty;
    const yPos = pad.top + plotH - frac * plotH;
    const label = val >= 100 ? Math.round(val) : val >= 10 ? val.toFixed(1) : val.toFixed(2);
    gridHtml += `<line class="chart-grid-line" x1="${pad.left}" y1="${yPos.toFixed(1)}" x2="${W - pad.right}" y2="${yPos.toFixed(1)}" />`;
    gridHtml += `<text class="chart-axis-text" x="${pad.left - 8}" y="${(yPos + 3).toFixed(1)}" text-anchor="end">${label}</text>`;
  }

  [0, 20, 40, 60, 80, 100].forEach((m) => {
    const xPos = sx(m);
    gridHtml += `<text class="chart-axis-text" x="${xPos.toFixed(1)}" y="${H - 6}" text-anchor="middle">${m}M</text>`;
  });

  const basePath = buildPath(seriesBase);
  const structPath = buildPath(seriesStruct);
  const gradIdBase = `gBase_${opts.id}`;
  const gradIdStruct = `gStruct_${opts.id}`;

  let dotsHtml = "";
  if (opts.interactive) {
    seriesBase.forEach((p, idx) => {
      dotsHtml += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.2" fill="var(--base-color)" opacity="0.85" class="chart-pt" data-series="BaselineHOPE" data-step="${p.step}" data-tok="${p.x}" data-val="${p.y}" />`;
    });
    seriesStruct.forEach((p, idx) => {
      dotsHtml += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.8" fill="var(--struct-color)" stroke="var(--bg-elevated)" stroke-width="1.2" class="chart-pt" data-series="StructHOPE" data-step="${p.step}" data-tok="${p.x}" data-val="${p.y}" />`;
    });
  }

  hostEl.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="${escapeHtml(opts.ariaLabel)}">
      <defs>
        <linearGradient id="${gradIdBase}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#f59e0b" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="#f59e0b" stop-opacity="0.0"/>
        </linearGradient>
        <linearGradient id="${gradIdStruct}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#10b981" stop-opacity="0.28"/>
          <stop offset="100%" stop-color="#10b981" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      ${gridHtml}
      ${seriesBase.length > 1 ? `<path d="${buildArea(seriesBase)}" fill="url(#${gradIdBase})" />` : ""}
      ${seriesStruct.length > 1 ? `<path d="${buildArea(seriesStruct)}" fill="url(#${gradIdStruct})" />` : ""}
      ${basePath ? `<path d="${basePath}" fill="none" stroke="var(--base-color)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />` : ""}
      ${structPath ? `<path d="${structPath}" fill="none" stroke="var(--struct-color)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />` : ""}
      ${dotsHtml}
    </svg>
  `;

  if (opts.interactive && chartTooltip) {
    hostEl.querySelectorAll(".chart-pt").forEach((pt) => {
      pt.addEventListener("mouseenter", (e) => {
        const s = pt.getAttribute("data-series");
        const step = pt.getAttribute("data-step");
        const tok = pt.getAttribute("data-tok");
        const val = pt.getAttribute("data-val");
        chartTooltip.innerHTML = `<strong>${s}</strong> • Step ${step}<br/>${tok}M tokens • Val PPL: <b>${val}</b>`;
        chartTooltip.classList.remove("hidden");
      });
      pt.addEventListener("mousemove", (e) => {
        const rect = hostEl.getBoundingClientRect();
        const x = Math.min(rect.width - 190, Math.max(8, e.clientX - rect.left + 12));
        const y = Math.max(8, e.clientY - rect.top - 42);
        chartTooltip.style.left = `${x}px`;
        chartTooltip.style.top = `${y}px`;
      });
      pt.addEventListener("mouseleave", () => chartTooltip.classList.add("hidden"));
    });
  }
}

function renderBenchmarkDashboard(data) {
  if (!data) return;
  state.benchData = data;
  const b = data.baseline || {};
  const s = data.struct_hope || {};
  const same = data.same_step_latest;
  const cap = data.vram_cap_mb || 3072;
  const hw = data.hardware || {};
  const parity = data.parity_audit || {};
  const bTargetM = b.target_tokens_m ?? (b.target_tokens ? Math.round(b.target_tokens / 1_000_000) : null);
  const sTargetM = s.target_tokens_m ?? (s.target_tokens ? Math.round(s.target_tokens / 1_000_000) : null);
  const targetLabel = sTargetM != null ? `${sTargetM}M` : "—";
  const totalStepsStr = (s.total_steps || b.total_steps || 0).toLocaleString("en-US");

  const isLive = s.status === "running" || b.status === "running";
  if (benchTabPulse) benchTabPulse.classList.toggle("hidden", !isLive);
  if (benchLivePill) {
    benchLivePill.textContent = isLive
      ? `LIVE • StructHOPE Step ${s.latest?.step ?? 0} / ${totalStepsStr} (${s.progress_pct ?? 0}%)`
      : s.status === "completed" && b.status === "completed"
        ? `HOÀN TẤT ${targetLabel} TOKENS • ĐÃ KIỂM TOÁN 100% THẬT`
        : `Trạng thái: Baseline=${b.status || "—"} | Struct=${s.status || "—"}`;
  }
  if ($("benchTrainTitle")) {
    $("benchTrainTitle").textContent = `BaselineHOPE vs StructHOPE — So sánh Thực nghiệm ${targetLabel} Tokens`;
  }
  if ($("benchTrainSubtabBtn")) {
    $("benchTrainSubtabBtn").textContent = `Huấn luyện ${targetLabel} Tokens (BaselineHOPE vs StructHOPE)`;
  }
  if ($("benchTrainSub")) {
    const sc = parity.shared_config || {};
    const parityTxt = parity.verified
      ? `Đã xác thực từ checkpoint .pt: 100% cùng tham số (batch=${sc.micro_batch_size}×${sc.grad_accum_steps}, chunk=${sc.chunk_size}, lr=${sc.lr}→${sc.min_lr}, wd=${sc.weight_decay}, seed=${sc.seed}) & cùng dataset ${sc.train_bin || "train_uint16.bin"}.`
      : "Dữ liệu đọc trực tiếp 100% từ log huấn luyện thật và checkpoint trên đĩa (không có số liệu ảo hóa).";
    $("benchTrainSub").textContent = parityTxt;
  }
  if ($("benchLossSub")) {
    $("benchLossSub").textContent = `Mẫu log thực tế dọc theo tiến trình 0 → ${targetLabel} tokens`;
  }
  if (benchUpdatedAt && s.latest?.timestamp) {
    benchUpdatedAt.textContent = `Cập nhật log: ${new Date(s.latest.timestamp).toLocaleTimeString("vi-VN")}`;
  }

  // KPI 1: BaselineHOPE (Best Val PPL — apples-to-apples with KPI 2)
  const bm = statusBadgeMeta(b.status);
  const kBaseSt = $("kpiBaseStatus");
  if (kBaseSt) { kBaseSt.textContent = bm.label; kBaseSt.className = `kpi-status-badge ${bm.cls}`; }
  if ($("kpiBasePpl")) $("kpiBasePpl").textContent = b.best_val ? `${b.best_val.val_ppl}` : "—";
  if ($("kpiBaseMeta")) $("kpiBaseMeta").textContent = `Best Val PPL (Step ${b.best_val?.step ?? "—"}) • ${(b.params || 15162672).toLocaleString("en-US")} params`;
  if ($("kpiBaseBar")) $("kpiBaseBar").style.width = `${b.progress_pct || 0}%`;
  if ($("kpiBaseFoot")) {
    $("kpiBaseFoot").textContent = b.exists
      ? `${b.latest.tokens_m}M / ${bTargetM != null ? `${bTargetM}M` : "—"} tok • Final PPL ${b.latest_val?.val_ppl ?? "—"} • Loss ${b.best_val?.val_loss ?? "—"} • ${b.avg_tok_per_sec} tok/s`
      : "Chưa có baseline_hope_train_log.jsonl";
  }

  // KPI 2: StructHOPE (Best Val PPL — apples-to-apples with KPI 1)
  const sm = statusBadgeMeta(s.status);
  const kStructSt = $("kpiStructStatus");
  if (kStructSt) { kStructSt.textContent = sm.label; kStructSt.className = `kpi-status-badge ${sm.cls}`; }
  if ($("kpiStructPpl")) $("kpiStructPpl").textContent = s.best_val ? `${s.best_val.val_ppl}` : "—";
  if ($("kpiStructMeta")) $("kpiStructMeta").textContent = `Best Val PPL (Step ${s.best_val?.step ?? "—"}) • ${(s.params || 15163494).toLocaleString("en-US")} params (+0.0054%)`;
  if ($("kpiStructBar")) $("kpiStructBar").style.width = `${s.progress_pct || 0}%`;
  if ($("kpiStructFoot")) {
    const etaStr = s.status === "running" ? ` • ETA ${formatEta(s.eta_sec)}` : "";
    $("kpiStructFoot").textContent = s.exists
      ? `${s.latest.tokens_m}M / ${sTargetM != null ? `${sTargetM}M` : "—"} tok • Final PPL ${s.latest_val?.val_ppl ?? "—"} • Loss ${s.best_val?.val_loss ?? "—"} • ${s.avg_tok_per_sec} tok/s${etaStr}`
      : "Chưa có struct_hope_train_log.jsonl";
  }

  // KPI 3: Same-Step Fair Comparison (Tăng = dương xanh +, giảm = đỏ -)
  const kDelta = $("kpiDeltaPpl");
  if (same) {
    if ($("kpiSameStepBadge")) $("kpiSameStepBadge").textContent = `Step ${same.step} (${same.tokens_m}M)`;
    const isPos = same.delta_ppl > 0;
    const isNeg = same.delta_ppl < 0;
    const arrow = isPos ? "▲ +" : isNeg ? "▼ " : "";
    const pctSign = same.delta_ppl_pct > 0 ? "+" : "";
    if (kDelta) {
      kDelta.textContent = `${arrow}${same.delta_ppl} (${pctSign}${same.delta_ppl_pct}%)`;
      kDelta.className = "kpi-big " + (isPos ? "pos" : isNeg ? "neg" : "");
    }
    if ($("kpiDeltaFoot")) {
      $("kpiDeltaFoot").textContent = `Baseline PPL ${same.baseline_ppl} vs StructHOPE PPL ${same.struct_ppl} • ΔLoss ${same.delta_loss > 0 ? "+" : ""}${same.delta_loss}`;
    }
  } else if (kDelta) {
    kDelta.textContent = "—";
    if ($("kpiDeltaFoot")) $("kpiDeltaFoot").textContent = "Chưa có mốc Validation chung.";
  }

  // KPI 4: VRAM & NaN Stability (Dynamic GPU label)
  const peakMax = Math.max(b.peak_vram_mb || 0, s.peak_vram_mb || 0);
  const totalNan = (b.nan_count || 0) + (s.nan_count || 0);
  if ($("kpiNanBadge")) {
    $("kpiNanBadge").textContent = `${totalNan} NaN`;
    $("kpiNanBadge").className = `kpi-status-badge ${totalNan === 0 ? "ok" : "warn"}`;
  }
  if ($("kpiVramVal")) $("kpiVramVal").textContent = peakMax > 0 ? `${peakMax.toFixed(1)} MB` : "—";
  if ($("kpiVramMeta")) {
    const gpuName = hw.device_name || hw.gpu_name || "GPU";
    const vramGb = hw.vram_gb ? `${hw.vram_gb} GB` : "";
    $("kpiVramMeta").textContent = `Trần an toàn ${Math.round(cap).toLocaleString("en-US")} MB (${gpuName} ${vramGb})`.trim();
  }
  if ($("kpiVramBar")) $("kpiVramBar").style.width = `${Math.min(100, (peakMax / cap) * 100).toFixed(1)}%`;
  if ($("kpiVramFoot")) {
    const diffMb = s.peak_vram_mb && b.peak_vram_mb ? (s.peak_vram_mb - b.peak_vram_mb).toFixed(1) : "—";
    $("kpiVramFoot").textContent = `Baseline ${b.peak_vram_mb || "—"} MB • Struct ${s.peak_vram_mb || "—"} MB (Δ ${diffMb} MB)`;
  }

  // Charts
  const baseValPts = (b.val_points || []).map((p) => ({ x: p.tokens_m, y: p.val_ppl, step: p.step }));
  const structValPts = (s.val_points || []).map((p) => ({ x: p.tokens_m, y: p.val_ppl, step: p.step }));
  renderDualSvgChart(chartValPpl, baseValPts, structValPts, {
    id: "ppl",
    logScale: state.pplLogScale,
    interactive: true,
    ariaLabel: "Biểu đồ Validation Perplexity BaselineHOPE và StructHOPE",
  });

  const baseTrainPts = (b.train_points || []).map((p) => ({ x: p.tokens_m, y: p.train_loss, step: p.step }));
  const structTrainPts = (s.train_points || []).map((p) => ({ x: p.tokens_m, y: p.train_loss, step: p.step }));
  renderDualSvgChart(chartTrainLoss, baseTrainPts, structTrainPts, {
    id: "loss",
    logScale: false,
    interactive: false,
    ariaLabel: "Biểu đồ Training Loss BaselineHOPE và StructHOPE",
  });

  // Same-Step Milestones Table (newest first; lower PPL = better -> delta-good)
  const ms = data.milestones || [];
  if (benchMilestoneCount) benchMilestoneCount.textContent = `${ms.length} mốc`;
  if (benchMilestonesBody) {
    if (ms.length === 0) {
      benchMilestonesBody.innerHTML = `<tr><td colspan="7" class="bench-empty-cell">Chưa có mốc Validation chung giữa hai mô hình.</td></tr>`;
    } else {
      benchMilestonesBody.innerHTML = [...ms]
        .reverse()
        .map((m) => {
          const isPos = m.delta_ppl > 0;
          const isNeg = m.delta_ppl < 0;
          const prefix = isPos ? "▲ +" : isNeg ? "▼ " : "";
          const cls = isPos ? "delta-pos" : isNeg ? "delta-neg" : "delta-flat";
          return `
            <tr>
              <td>#${m.step}</td>
              <td>${m.tokens_m.toFixed(2)}M</td>
              <td>${m.baseline_loss.toFixed(4)}</td>
              <td>${m.struct_loss.toFixed(4)}</td>
              <td>${m.baseline_ppl.toFixed(2)}</td>
              <td><strong>${m.struct_ppl.toFixed(2)}</strong></td>
              <td class="${cls}">${prefix}${m.delta_ppl_pct.toFixed(2)}%</td>
            </tr>
          `;
        })
        .join("");
    }
  }

  // Parity Audit, Eval Summary, Long-Context & Ablations
  if (benchAblationGrid) {
    const ab1 = data.ablations?.no_st_cms || { exists: false };
    const ab2 = data.ablations?.no_struct_dgd || { exists: false };
    const ev = data.eval_summary;

    // 1. Parameter & Dataset Parity Audit Card (read directly from .pt checkpoints)
    let parityHtml = "";
    if (parity && parity.shared_config) {
      const sc = parity.shared_config;
      const badgeCls = parity.verified ? "ok" : "warn";
      const badgeTxt = parity.verified ? "100% KHỚP THAM SỐ" : `Lệch ${(parity.diffs || []).length} tham số`;
      parityHtml = `
        <div class="ablation-item">
          <div class="ablation-top">
            <span class="ablation-name">Kiểm toán Đồng bộ Tham số &amp; Dataset (đọc từ file .pt)</span>
            <span class="kpi-status-badge ${badgeCls}">${badgeTxt}</span>
          </div>
          <div class="eval-mini-grid">
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">Ngân sách &amp; Seed</div>
              <div class="eval-mini-val">${((sc.target_tokens || 0) / 1e6).toFixed(0)}M tok • seed=${sc.seed ?? "—"} • TBPTT=${sc.tbptt_chunks ?? "—"}</div>
            </div>
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">Batch &amp; Chunk Size</div>
              <div class="eval-mini-val">bs=${sc.micro_batch_size} × accum=${sc.grad_accum_steps} • chunk=${sc.chunk_size}</div>
            </div>
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">LR Schedule &amp; WD</div>
              <div class="eval-mini-val">${sc.lr} → ${sc.min_lr} • wd=${sc.weight_decay} • warmup=${sc.warmup_steps}</div>
            </div>
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">Dataset nhị phân dùng chung</div>
              <div class="eval-mini-val">${escapeHtml(sc.train_bin || "—")} / ${escapeHtml(sc.val_bin || "—")}</div>
            </div>
          </div>
        </div>
      `;
    }

    const renderAb = (title, ab) => {
      const m = statusBadgeMeta(ab.status);
      const legacyTag = ab.is_legacy_run ? " • (log đợt cũ)" : "";
      const abTargetM = ab.target_tokens_m || 20;
      const desc = ab.exists && ab.latest
        ? `${ab.latest.tokens_m}M / ${abTargetM}M tok • Best Val PPL: ${ab.best_val?.val_ppl ?? "—"} • Peak VRAM: ${ab.peak_vram_mb} MB${legacyTag}`
        : "Chưa chạy cho đợt mới này.";
      return `
        <div class="ablation-item">
          <div class="ablation-top">
            <span class="ablation-name">${escapeHtml(title)}</span>
            <span class="kpi-status-badge ${m.cls}">${m.label}${ab.is_legacy_run ? " (Cũ)" : ""}</span>
          </div>
          <div class="ablation-desc">${escapeHtml(desc)}</div>
        </div>
      `;
    };

    let evalHtml = `<div class="ablation-item"><div class="ablation-top"><span class="ablation-name">Đánh giá Tổng hợp (eval_struct_hope_suite.py)</span><span class="kpi-status-badge">Chưa có</span></div><div class="ablation-desc">Chưa xuất struct_hope_eval_comparison.json.</div></div>`;
    const evModels = ev?.models || ev?.table_1_main || null;
    if (ev && evModels) {
      const eb = evModels.baseline_hope || {};
      const es = evModels.struct_hope || {};
      const lk = ev.leakage_audit || {};
      const pplDiffNum = eb.val_ppl && es.val_ppl ? ((es.val_ppl - eb.val_ppl) / eb.val_ppl) * 100 : null;
      const pplDiff = pplDiffNum !== null ? `${pplDiffNum > 0 ? "+" : ""}${pplDiffNum.toFixed(2)}%` : "—";
      const pplCls = pplDiffNum !== null ? (pplDiffNum > 0 ? "delta-pos" : pplDiffNum < 0 ? "delta-neg" : "delta-flat") : "";
      const rougeBetter = (es.summary_rouge_l_pct ?? 0) >= (eb.summary_rouge_l_pct ?? 0);
      evalHtml = `
        <div class="ablation-item">
          <div class="ablation-top">
            <span class="ablation-name">Đánh giá Tổng hợp (best.pt • ${targetLabel} Fair Run)</span>
            <span class="kpi-status-badge ok">Đã đo thực tế</span>
          </div>
          <div class="eval-mini-grid">
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">Eval Val PPL (Struct vs Base)</div>
              <div class="eval-mini-val ${pplCls}">${es.val_ppl ?? "—"} vs ${eb.val_ppl ?? "—"} (${pplDiff})</div>
            </div>
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">Summary ROUGE-L • QA F1</div>
              <div class="eval-mini-val ${rougeBetter ? "delta-good" : ""}">${es.summary_rouge_l_pct ?? 0}% vs ${eb.summary_rouge_l_pct ?? 0}% • F1 ${es.qa_f1_pct ?? 0}% vs ${eb.qa_f1_pct ?? 0}%</div>
            </div>
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">Doc / Section Boundary Loss</div>
              <div class="eval-mini-val">${es.doc_boundary_loss ?? "—"} vs ${eb.doc_boundary_loss ?? "—"} • ${es.section_boundary_loss ?? "—"} vs ${eb.section_boundary_loss ?? "—"}</div>
            </div>
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">Kiểm toán Zero-Leakage</div>
              <div class="eval-mini-val">${lk.zero_leakage_enforced ? `Chặn ${lk.blocked_overlap_count ?? 0} mẫu trùng • ${(lk.total_train_tokens || 0).toLocaleString("en-US")} tok` : "—"}</div>
            </div>
          </div>
        </div>
      `;
    }

    let longCtxHtml = "";
    const ml = data.multidoc_longctx;
    const mc = ml?.multidoc_continual || null;
    if (ml && ml.long_context_16k && mc) {
      const b16 = ml.long_context_16k.baseline_hope || {};
      const s16 = ml.long_context_16k.struct_hope || {};
      const n16 = mc["16"] || mc[16] || null;
      const n20 = mc["20"] || mc[20] || null;
      const bPpl16 = b16.buckets?.["8K-16K"]?.ppl ?? "—";
      const sPpl16 = s16.buckets?.["8K-16K"]?.ppl ?? "—";
      const sCos16 = s16.m_slow_cos_drift_16k != null ? `${s16.m_slow_cos_drift_16k} vs ${b16.m_slow_cos_drift_16k ?? "—"}` : (s16.m_slow_norm_max ?? "—");
      const em16 = n16 ? `${n16.struct_flat_stream?.em_pct ?? "—"}% vs ${n16.baseline_flat_stream?.em_pct ?? "—"}%` : "—";
      const route20Val = n20?.struct_isolated_bank_384?.route_acc_pct;
      const route20 = route20Val != null ? `${route20Val}% (N=20)` : "—";
      const bwt16 = n16 ? `${n16.struct_flat_stream?.bwt_delta_nll ?? "—"} vs ${n16.baseline_flat_stream?.bwt_delta_nll ?? "—"}` : "—";
      const devLabel = ml.device || hw.device_name || hw.gpu_name || "GPU";
      const bucketCount = Object.keys(s16.buckets || {}).length;
      longCtxHtml = `
        <div class="ablation-item">
          <div class="ablation-top">
            <span class="ablation-name">16K Long-Context &amp; Multi-Doc Streaming (${escapeHtml(devLabel)})</span>
            <span class="kpi-status-badge ok">${bucketCount} Buckets • Route@20 = ${route20Val != null ? `${route20Val}%` : "—"}</span>
          </div>
          <div class="eval-mini-grid">
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">8K–16K PPL (Struct vs Base)</div>
              <div class="eval-mini-val">${sPpl16} vs ${bPpl16}</div>
            </div>
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">Multi-Doc N=16 EM • BWT ΔNLL</div>
              <div class="eval-mini-val">${em16} • ${bwt16}</div>
            </div>
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">Struct-Bridge RRF Route Acc</div>
              <div class="eval-mini-val">${route20}</div>
            </div>
            <div class="eval-mini-cell">
              <div class="eval-mini-lbl">cos(M_slow 16K) • Peak VRAM</div>
              <div class="eval-mini-val">${sCos16} • ${ml.peak_vram_mb ?? "—"} MB</div>
            </div>
          </div>
        </div>
      `;
    }

    let paretoHtml = "";
    const ep = data.edge_pareto;
    if (ep && Array.isArray(ep.models)) {
      const pRows = ep.models
        .map(
          (m) =>
            `<div class="eval-mini-cell"><div class="eval-mini-lbl">${escapeHtml(m.name)} (${escapeHtml(m.params)})</div><div class="eval-mini-val ${m.runs_on_4gb_gpu ? "delta-good" : "delta-warn"}">${m.vram_16k_mb != null ? `${m.vram_16k_mb} MB @16K` : "Chưa đo 16K"} • Weight ${m.cpu_ram_mb} MB • ${m.runs_on_4gb_gpu ? "✅ Chạy mượt 4GB" : "❌ OOM 4GB"}</div></div>`
        )
        .join("");
      paretoHtml = `
        <div class="ablation-item">
          <div class="ablation-top">
            <span class="ablation-name">Sovereign Air-Gapped Edge Pareto (NĐ 13/2023/NĐ-CP)</span>
            <span class="kpi-status-badge ok">0% Cloud</span>
          </div>
          <div class="eval-mini-grid">${pRows}</div>
        </div>
      `;
    }
    benchAblationGrid.innerHTML =
      parityHtml +
      evalHtml +
      longCtxHtml +
      renderAb("Ablation 1: w/o ST-CMS (20M)", ab1) +
      renderAb("Ablation 2: w/o Structure-Gated DGD (20M)", ab2) +
      paretoHtml;
  }
}

async function fetchBenchmarkCompare() {
  try {
    const res = await fetch("/api/benchmark/compare");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderBenchmarkDashboard(data);
  } catch (err) {
    if (benchLivePill) benchLivePill.textContent = `Lỗi tải log: ${err.message}`;
  }
}

if (benchRefreshBtn) {
  benchRefreshBtn.addEventListener("click", () => {
    fetchBenchmarkCompare();
    showToast("Đã làm mới dữ liệu so sánh từ log thật");
  });
}

if (pplScaleLogBtn && pplScaleLinearBtn) {
  pplScaleLogBtn.addEventListener("click", () => {
    state.pplLogScale = true;
    pplScaleLogBtn.classList.add("active");
    pplScaleLinearBtn.classList.remove("active");
    if (state.benchData) renderBenchmarkDashboard(state.benchData);
  });
  pplScaleLinearBtn.addEventListener("click", () => {
    state.pplLogScale = false;
    pplScaleLinearBtn.classList.add("active");
    pplScaleLogBtn.classList.remove("active");
    if (state.benchData) renderBenchmarkDashboard(state.benchData);
  });
}

function setupBenchmarkAutoRefresh() {
  if (state.benchTimer) clearInterval(state.benchTimer);
  state.benchTimer = setInterval(() => {
    if (state.activeView === "benchmark" && (!benchAutoRefresh || benchAutoRefresh.checked)) {
      fetchBenchmarkCompare();
    }
  }, 30000);
}

// ==========================================================================
// Tools: Live Oscilloscope XAI, Audit Export
// ==========================================================================
const exportAuditBtn = $("exportAuditBtn");
const runOscilloscopeBtn = $("runOscilloscopeBtn");
const oscilloscopeBox = $("oscilloscopeBox");

function escapeMdCell(val) {
  return String(val ?? "—").replace(/\|/g, "/").replace(/\r?\n+/g, " ").trim();
}

function appendLocalReportToChat(userPrompt, mdContent, gateActivations = null, latencySec = 0) {
  if (state.activeView !== "chat") setActiveView("chat");
  let sess = getActiveSession();
  if (!sess) {
    sess = createNewSession(userPrompt.slice(0, 46));
  } else if (sess.messages.length === 0) {
    sess.title = userPrompt.slice(0, 46);
  }
  sess.messages.push({ role: "user", content: userPrompt });
  sess.messages.push({
    role: "assistant",
    content: mdContent,
    citations: [],
    gate_activations: gateActivations,
    telemetry: {
      engine: "Struct-HOPE Competition Workbench (Air-Gapped)",
      latency_sec: latencySec,
    },
  });
  saveSessions();
  renderHistory();
  renderActiveSession();
  if (gateActivations) renderGateVisualizer(gateActivations);
}

if (runOscilloscopeBtn && oscilloscopeBox) {
  runOscilloscopeBtn.addEventListener("click", async () => {
    const docId = state.selfStudyDocId || state.documents.find((d) => d.enabled)?.doc_id || state.documents[0]?.doc_id;
    if (!docId) {
      showToast("Chưa có tài liệu nào để chạy Oscilloscope.");
      return;
    }
    oscilloscopeBox.classList.remove("hidden");
    oscilloscopeBox.innerHTML = `<div class="self-study-empty">Đang chạy Struct-HOPE 15.16M qua từng khối văn bản...</div>`;
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/oscilloscope?max_blocks=8&compare_baseline=true`);
      const data = await res.json();
      if (!res.ok || !data.available) {
        oscilloscopeBox.innerHTML = `<div class="self-study-empty">${escapeHtml(data.error || "Không tải được checkpoint Struct-HOPE.")}</div>`;
        return;
      }
      const rowsHtml = (data.blocks || [])
        .map((b) => {
          const heat = Math.min(100, Math.round((Number(b.lss) || 0) * 65));
          const bg = `rgba(239, 68, 68, ${(0.08 + (heat / 100) * 0.28).toFixed(2)})`;
          const baseCmp = b.baseline_m_slow_norm != null ? ` | Base ‖Ms‖=${b.baseline_m_slow_norm}` : "";
          return `
            <div style="padding:6px 8px;border-radius:6px;margin-bottom:5px;background:${bg};border:1px solid var(--border);font-size:11px;line-height:1.35;">
              <div style="display:flex;justify-content:space-between;font-weight:600;">
                <span>#${b.index} ${escapeHtml(b.tag)} ${escapeHtml(b.section)}</span>
                <span>LSS=${b.lss}</span>
              </div>
              <div style="color:var(--text-muted);margin-top:2px;">
                α_f=${b.alpha_fast} • α_s=${b.alpha_slow} • ‖Mf‖=${b.m_fast_norm} • ‖Ms‖=${b.m_slow_norm}${baseCmp} • Mid=${b.trig_mid}/6 Low=${b.trig_low}/6
              </div>
            </div>`;
        })
        .join("");
      oscilloscopeBox.innerHTML =
        `<div style="font-size:11px;color:var(--text-muted);margin-bottom:6px;"><strong>${escapeHtml(data.doc_name)}</strong> (${data.device} • ${data.trace_ms}ms)</div>` +
        rowsHtml;
    } catch (err) {
      oscilloscopeBox.innerHTML = `<div class="self-study-empty">Lỗi Oscilloscope: ${escapeHtml(err.message)}</div>`;
    }
  });
}

if (exportAuditBtn) {
  exportAuditBtn.addEventListener("click", () => {
    const sess = getActiveSession();
    if (!sess || !sess.messages || sess.messages.length === 0) {
      showToast("Chưa có hội thoại nào để xuất báo cáo Word.");
      return;
    }
    const activeDocsStr =
      state.documents
        .filter((d) => d.enabled)
        .map((d) => escapeHtml(d.name))
        .join(", ") || "Không có";

    const sectionsHtml = sess.messages
      .map((m, idx) => {
        const turnNo = Math.floor(idx / 2) + 1;
        const roleHeading = m.role === "user" ? `Câu hỏi #${turnNo}` : `Kết quả #${turnNo}`;
        const bodyHtml =
          m.role === "user"
            ? `<p>${escapeHtml(m.content || "").replace(/\n/g, "<br/>")}</p>`
            : renderMarkdown(m.content || "");
        let extraHtml = "";
        if (m.gate_activations && m.gate_activations.source === "struct_hope_sft_tensors") {
          const g = m.gate_activations;
          extraHtml += `<p class="meta-note">Telemetry Struct-HOPE 15.16M: g1=${g.g1_paragraph_pct}%, g2=${g.g2_section_pct}%, g3=${g.g3_document_pct}%, LSS=${g.lss_context}, ||M_slow||=${g.m_slow_norm}</p>`;
        }
        if (Array.isArray(m.citations) && m.citations.length > 0) {
          const citItems = m.citations
            .slice(0, 10)
            .map((c, i) => {
              const pg =
                c.page_start && c.page_end && c.page_start !== c.page_end
                  ? `Trang ${c.page_start}–${c.page_end}`
                  : c.page_number
                    ? `Trang ${c.page_number}`
                    : "";
              return `<li>[${i + 1}] <b>${escapeHtml(c.doc_name || "")}</b> — ${escapeHtml(c.section_path || c.section || "")}${pg ? ` (${pg})` : ""}</li>`;
            })
            .join("");
          extraHtml += `<div class="sources-box"><strong>Nguồn trích dẫn:</strong><ul>${citItems}</ul></div>`;
        }
        return `<div class="turn-block ${m.role === "user" ? "turn-user" : "turn-assistant"}"><h2>${roleHeading}</h2>${bodyHtml}${extraHtml}</div>`;
      })
      .join("\n");

    const wordHtml = `<!DOCTYPE html>
<html xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:w="urn:schemas-microsoft-com:office:word" xmlns="http://www.w3.org/TR/REC-html40" lang="vi">
<head>
<meta charset="UTF-8" />
<title>Báo Cáo Hỏi Đáp Tài Liệu — Struct-HOPE + SA-CMS</title>
<style>
  body { font-family: "Times New Roman", Times, serif; font-size: 13pt; line-height: 1.5; color: #111; margin: 2cm; }
  h1 { font-size: 17pt; color: #1e3a8a; border-bottom: 1.5pt solid #1e3a8a; padding-bottom: 6pt; }
  h2 { font-size: 14pt; color: #0f172a; margin-top: 14pt; margin-bottom: 6pt; }
  h3 { font-size: 13pt; color: #1e293b; margin-top: 10pt; margin-bottom: 4pt; }
  p { margin: 4pt 0 8pt 0; text-align: justify; }
  ul, ol { margin: 4pt 0 8pt 18pt; }
  li { margin-bottom: 4pt; }
  blockquote { border-left: 3pt solid #3b82f6; padding: 4pt 10pt; margin: 8pt 0; color: #334155; background: #f8fafc; }
  table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 12pt; }
  th, td { border: 1pt solid #94a3b8; padding: 5pt 8pt; text-align: left; }
  th { background: #e2e8f0; }
  .meta-header { font-size: 11.5pt; color: #334155; margin-bottom: 12pt; }
  .meta-note { font-size: 11pt; color: #475569; font-style: italic; }
  .sources-box { font-size: 11.5pt; color: #1e293b; background: #f1f5f9; padding: 6pt 10pt; margin-top: 6pt; }
  .turn-block { margin-bottom: 14pt; }
</style>
</head>
<body>
  <h1>Báo Cáo Hỏi Đáp Tài Liệu — Struct-HOPE + SA-CMS</h1>
  <div class="meta-header">
    <div><strong>Thời gian xuất:</strong> ${escapeHtml(new Date().toLocaleString("vi-VN"))}</div>
    <div><strong>Tài liệu đang bật:</strong> ${activeDocsStr}</div>
  </div>
  ${sectionsHtml}
</body>
</html>`;

    const blob = new Blob(["\ufeff", wordHtml], { type: "application/msword;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `struct_hope_report_${Date.now()}.doc`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast("Đã xuất báo cáo phiên chat ra file Word (.doc).");
  });
}

// ==========================================================================
// Authentication UI (Login / Register / Google / Guest)
// ==========================================================================
const AUTH_TOKEN_KEY = "sa_cms_auth_token";
const AUTH_USER_KEY = "sa_cms_auth_user";
const AUTH_GUEST_KEY = "sa_cms_guest";

const _nativeFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
  const url = typeof input === "string" ? input : (input && input.url) || "";
  const tok = localStorage.getItem(AUTH_TOKEN_KEY);
  if (tok && url.startsWith("/api/")) {
    const headers = new Headers(init.headers || (typeof input !== "string" && input.headers) || {});
    if (!headers.has("Authorization")) {
      headers.set("Authorization", `Bearer ${tok}`);
    }
    init = { ...init, headers };
  }
  return _nativeFetch(input, init);
};

async function initAuthUI() {
  const overlay = document.getElementById("authOverlay");
  const tabLogin = document.getElementById("authTabLogin");
  const tabRegister = document.getElementById("authTabRegister");
  const titleEl = document.getElementById("authTitle");
  const subEl = document.getElementById("authSubtitle");
  const form = document.getElementById("authForm");
  const emailInput = document.getElementById("authEmailInput");
  const pwInput = document.getElementById("authPasswordInput");
  const confirmGroup = document.getElementById("authConfirmGroup");
  const confirmInput = document.getElementById("authConfirmInput");
  const forgotRow = document.getElementById("authForgotRow");
  const forgotBtn = document.getElementById("forgotPwBtn");
  const togglePwBtn = document.getElementById("toggleAuthPwBtn");
  const errEl = document.getElementById("authErrorMsg");
  const submitBtn = document.getElementById("authSubmitBtn");
  const submitLabel = document.getElementById("authSubmitLabel");
  const switchPrefix = document.getElementById("authSwitchPrefix");
  const switchBtn = document.getElementById("authSwitchBtn");
  const quickBox = document.getElementById("authQuickBox");
  const quickBtns = quickBox ? Array.from(quickBox.querySelectorAll(".auth-quick-btn")) : [];
  const guestBtn = document.getElementById("authGuestBtn");
  const userBtn = document.getElementById("authUserBtn");
  const userAvatar = document.getElementById("authUserAvatar");
  const profileMenu = document.getElementById("profileMenu");
  const profileMenuName = document.getElementById("profileMenuName");
  const profileMenuStatus = document.getElementById("profileMenuStatus");
  const profileInfoBtn = document.getElementById("profileInfoBtn");
  const profileLogoutBtn = document.getElementById("profileLogoutBtn");
  const profileLogoutLabel = document.getElementById("profileLogoutLabel");
  const profileModal = document.getElementById("profileModal");
  const profileModalTitle = document.getElementById("profileModalTitle");
  const profileModalSub = document.getElementById("profileModalSub");
  const profileModalBody = document.getElementById("profileModalBody");
  const closeProfileModalBtn = document.getElementById("closeProfileModalBtn");

  if (!overlay || !form) return;

  let authMode = "login";

  function showErr(msg) {
    if (!errEl) return;
    if (!msg) {
      errEl.textContent = "";
      errEl.classList.add("hidden");
    } else {
      errEl.textContent = msg;
      errEl.classList.remove("hidden");
    }
  }

  function setAuthMode(mode) {
    authMode = mode === "register" ? "register" : "login";
    showErr("");
    if (tabLogin) {
      tabLogin.classList.toggle("active", authMode === "login");
      tabLogin.setAttribute("aria-selected", authMode === "login" ? "true" : "false");
    }
    if (tabRegister) {
      tabRegister.classList.toggle("active", authMode === "register");
      tabRegister.setAttribute("aria-selected", authMode === "register" ? "true" : "false");
    }
    if (authMode === "login") {
      if (titleEl) titleEl.textContent = "Chào mừng trở lại";
      if (subEl) subEl.textContent = "Đăng nhập để tiếp tục trò chuyện cùng Struct-HOPE.";
      if (submitLabel) submitLabel.textContent = "Đăng nhập";
      if (confirmGroup) confirmGroup.classList.add("hidden");
      if (confirmInput) confirmInput.required = false;
      if (forgotRow) forgotRow.classList.remove("hidden");
      if (quickBox) quickBox.classList.remove("hidden");
      if (switchPrefix) switchPrefix.textContent = "Chưa có tài khoản?";
      if (switchBtn) switchBtn.textContent = "Đăng ký ngay";
    } else {
      if (titleEl) titleEl.textContent = "Tạo tài khoản mới";
      if (subEl) subEl.textContent = "Đăng ký để lưu lịch sử trò chuyện và tài liệu của bạn.";
      if (submitLabel) submitLabel.textContent = "Đăng ký";
      if (confirmGroup) confirmGroup.classList.remove("hidden");
      if (confirmInput) confirmInput.required = true;
      if (forgotRow) forgotRow.classList.add("hidden");
      if (quickBox) quickBox.classList.add("hidden");
      if (switchPrefix) switchPrefix.textContent = "Đã có tài khoản?";
      if (switchBtn) switchBtn.textContent = "Đăng nhập ngay";
    }
  }

  function updateUserPill(user) {
    state.user = user || null;
    if (user && user.username) {
      const shownName = (user.display_name || "").trim() || user.username;
      const initial = String(shownName).trim().charAt(0).toUpperCase() || "U";
      if (userAvatar) userAvatar.textContent = initial;
      if (userBtn) userBtn.title = `Tài khoản: ${shownName}`;
      if (profileMenuName) profileMenuName.textContent = shownName;
      if (profileMenuStatus) profileMenuStatus.textContent = user.plan || "Đã đăng nhập";
      if (profileLogoutLabel) profileLogoutLabel.textContent = "Đăng xuất";
    } else {
      if (userAvatar) {
        userAvatar.innerHTML = `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>`;
      }
      if (userBtn) userBtn.title = "Tài khoản (Khách)";
      if (profileMenuName) profileMenuName.textContent = "Khách";
      if (profileMenuStatus) profileMenuStatus.textContent = "Chưa đăng nhập";
      if (profileLogoutLabel) profileLogoutLabel.textContent = "Đăng nhập";
    }
  }

  async function applyLoginSession(data) {
    let userObj = data.user;
    if (data.token && userObj && !userObj.plan) {
      try {
        const meRes = await _nativeFetch("/api/auth/me", {
          headers: { Authorization: `Bearer ${data.token}` },
        });
        if (meRes.ok) {
          const meData = await meRes.json();
          if (meData.authenticated && meData.user) {
            userObj = meData.user;
          }
        }
      } catch (_) {}
    }
    const prevUid = state.user && (state.user.id || state.user.username) ? String(state.user.id || state.user.username).trim() : "guest";
    const nextUid = userObj && (userObj.id || userObj.username) ? String(userObj.id || userObj.username).trim() : "guest";
    localStorage.setItem(AUTH_TOKEN_KEY, data.token);
    localStorage.setItem(AUTH_USER_KEY, JSON.stringify(userObj));
    sessionStorage.removeItem(AUTH_GUEST_KEY);
    updateUserPill(userObj);
    if (prevUid !== nextUid) {
      resetChatSessionsForUser(userObj, { clearPrevStorage: false });
    }
    overlay.classList.add("hidden");
    showErr("");
    showToast(`Xin chào, ${(userObj.display_name || "").trim() || userObj.username}!`);
  }

  quickBtns.forEach((btn) => {
    btn.addEventListener("click", async () => {
      const username = (btn.dataset.quickUser || "").trim();
      const password = btn.dataset.quickPass || "";
      if (!username || !password) return;
      if (emailInput) emailInput.value = username;
      if (pwInput) pwInput.value = password;
      showErr("");
      quickBtns.forEach((b) => (b.disabled = true));
      if (submitBtn) submitBtn.disabled = true;
      try {
        const loginRes = await _nativeFetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, password }),
        });
        const loginData = await loginRes.json();
        if (!loginRes.ok) {
          throw new Error(loginData.detail || "Không thể đăng nhập nhanh.");
        }
        await applyLoginSession(loginData);
      } catch (err) {
        showErr(err.message || "Có lỗi xảy ra khi đăng nhập nhanh.");
      } finally {
        quickBtns.forEach((b) => (b.disabled = false));
        if (submitBtn) submitBtn.disabled = false;
      }
    });
  });

  if (tabLogin) tabLogin.addEventListener("click", () => setAuthMode("login"));
  if (tabRegister) tabRegister.addEventListener("click", () => setAuthMode("register"));
  if (switchBtn) {
    switchBtn.addEventListener("click", () => {
      setAuthMode(authMode === "login" ? "register" : "login");
    });
  }

  if (togglePwBtn && pwInput) {
    togglePwBtn.addEventListener("click", () => {
      const nextType = pwInput.type === "password" ? "text" : "password";
      pwInput.type = nextType;
      if (confirmInput) confirmInput.type = nextType;
    });
  }

  if (forgotBtn) {
    forgotBtn.addEventListener("click", () => {
      showToast("Vui lòng liên hệ quản trị viên hoặc đăng ký tài khoản mới.");
    });
  }

  if (guestBtn) {
    guestBtn.addEventListener("click", () => {
      sessionStorage.setItem(AUTH_GUEST_KEY, "1");
      overlay.classList.add("hidden");
      const hadUser = Boolean(state.user);
      updateUserPill(null);
      if (hadUser) {
        resetChatSessionsForUser(null, { clearPrevStorage: false });
      }
    });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = (emailInput ? emailInput.value : "").trim();
    const password = pwInput ? pwInput.value : "";
    if (username.length < 3) {
      showErr("Email hoặc tên đăng nhập phải có ít nhất 3 ký tự.");
      return;
    }
    if (password.length < 4) {
      showErr("Mật khẩu phải có ít nhất 4 ký tự.");
      return;
    }
    if (authMode === "register") {
      const confirmPw = confirmInput ? confirmInput.value : "";
      if (password !== confirmPw) {
        showErr("Mật khẩu xác nhận không khớp.");
        return;
      }
    }

    showErr("");
    if (submitBtn) submitBtn.disabled = true;
    try {
      if (authMode === "register") {
        const regRes = await _nativeFetch("/api/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, password }),
        });
        const regData = await regRes.json();
        if (!regRes.ok) {
          throw new Error(regData.detail || "Đăng ký thất bại.");
        }
      }
      const loginRes = await _nativeFetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      const loginData = await loginRes.json();
      if (!loginRes.ok) {
        throw new Error(loginData.detail || "Sai tài khoản hoặc mật khẩu.");
      }
      await applyLoginSession(loginData);
    } catch (err) {
      showErr(err.message || "Có lỗi xảy ra khi xác thực.");
    } finally {
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  function closeProfileMenu() {
    if (profileMenu) profileMenu.classList.add("hidden");
    if (userBtn) userBtn.setAttribute("aria-expanded", "false");
  }

  if (userBtn && profileMenu) {
    userBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = profileMenu.classList.contains("hidden");
      profileMenu.classList.toggle("hidden", !willOpen);
      userBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    });
    document.addEventListener("click", (e) => {
      if (!profileMenu.classList.contains("hidden") && !profileMenu.contains(e.target) && !userBtn.contains(e.target)) {
        closeProfileMenu();
      }
    });
  }

  if (closeProfileModalBtn && profileModal) {
    closeProfileModalBtn.addEventListener("click", () => profileModal.classList.add("hidden"));
    profileModal.addEventListener("click", (e) => {
      if (e.target === profileModal) profileModal.classList.add("hidden");
    });
  }

  const profileModalCard = document.getElementById("profileModalCard");

  if (profileInfoBtn && profileModal) {
    profileInfoBtn.addEventListener("click", () => {
      closeProfileMenu();
      let u = null;
      try {
        u = JSON.parse(localStorage.getItem(AUTH_USER_KEY) || "null");
      } catch (_) {}
      const totalDocs = (state.documents || []).length;
      const activeDocs = (state.documents || []).filter((d) => d.enabled).length;
      const shownName = u ? ((u.display_name || "").trim() || u.username) : "Khách";
      const handleRaw = u ? String(u.username || "") : "khach";
      const handleText = handleRaw.includes("@") ? handleRaw : `@${handleRaw}`;
      const avatarChar = String(shownName).trim().charAt(0).toUpperCase() || "K";
      const planText = (u && u.plan) || "Cơ bản (Miễn phí)";
      const initialBio = u ? String(u.bio || "").slice(0, 180) : "";

      if (profileModalCard) profileModalCard.classList.add("profile-split-mode");
      if (profileModalTitle) profileModalTitle.textContent = "Hồ sơ của bạn";
      if (profileModalBody) {
        profileModalBody.innerHTML = `
          <div class="profile-split">
            <aside class="profile-aside">
              <svg class="profile-aside-ornament" viewBox="0 0 200 200" fill="none" aria-hidden="true">
                <ellipse cx="118" cy="96" rx="82" ry="62" stroke="rgba(147,197,253,0.14)" stroke-width="1.2" transform="rotate(-18 118 96)" />
                <ellipse cx="118" cy="96" rx="68" ry="50" stroke="rgba(147,197,253,0.18)" stroke-width="1.2" transform="rotate(-18 118 96)" />
                <ellipse cx="118" cy="96" rx="54" ry="38" stroke="rgba(96,165,250,0.22)" stroke-width="1.2" transform="rotate(-18 118 96)" />
                <ellipse cx="118" cy="96" rx="40" ry="27" stroke="rgba(96,165,250,0.28)" stroke-width="1.2" transform="rotate(-18 118 96)" />
                <ellipse cx="118" cy="96" rx="26" ry="17" stroke="rgba(147,197,253,0.34)" stroke-width="1.2" transform="rotate(-18 118 96)" />
                <path d="M118 76 L122.2 91.8 L138 96 L122.2 100.2 L118 116 L113.8 100.2 L98 96 L113.8 91.8 Z" fill="rgba(147,197,253,0.62)" />
                <circle cx="152" cy="128" r="2.2" fill="rgba(147,197,253,0.8)" />
              </svg>

              <div class="profile-aside-top">
                <div class="profile-brand-badge">
                  <span class="profile-brand-icon" aria-hidden="true">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                      <path d="M12 2L14.5 9.5L22 12L14.5 14.5L12 22L9.5 14.5L2 12L9.5 9.5L12 2Z" />
                    </svg>
                  </span>
                  <span class="profile-brand-text">Tài khoản Struct-HOPE</span>
                </div>

                <div id="profileBannerAvatar" class="profile-avatar-tile">${escapeHtml(avatarChar)}</div>
                <div id="profileBannerName" class="profile-aside-name">${escapeHtml(shownName)}</div>
                <div class="profile-aside-handle">${escapeHtml(handleText)}</div>
              </div>

              <div class="profile-aside-stats">
                <div class="profile-stat-row">
                  <span class="profile-stat-icon" aria-hidden="true">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
                      <path d="M12 3L14.2 9.8L21 12L14.2 14.2L12 21L9.8 14.2L3 12L9.8 9.8L12 3Z" />
                    </svg>
                  </span>
                  <div>
                    <div class="profile-stat-label">Gói hiện tại</div>
                    <div class="profile-stat-value">${escapeHtml(planText)}</div>
                  </div>
                </div>
                <div class="profile-stat-row">
                  <span class="profile-stat-icon" aria-hidden="true">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                      <polyline points="14 2 14 8 20 8" />
                      <line x1="8" y1="13" x2="16" y2="13" />
                      <line x1="8" y1="17" x2="13" y2="17" />
                    </svg>
                  </span>
                  <div>
                    <div class="profile-stat-label">Tài liệu đang bật</div>
                    <div class="profile-stat-value">${activeDocs} / ${totalDocs} tài liệu</div>
                  </div>
                </div>
              </div>
            </aside>

            <div class="profile-main">
              <div class="profile-main-head">
                <div>
                  <h2 class="profile-main-title">Hồ sơ của bạn</h2>
                  <p class="profile-main-sub">Chỉnh sửa thông tin hiển thị trong không gian trò chuyện.</p>
                </div>
                <button id="profileSplitCloseBtn" class="profile-close-circle" type="button" title="Đóng" aria-label="Đóng cửa sổ hồ sơ">
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <line x1="18" y1="6" x2="6" y2="18" />
                    <line x1="6" y1="6" x2="18" y2="18" />
                  </svg>
                </button>
              </div>

              <form id="profileEditForm" class="profile-edit-form">
                <div>
                  <div class="profile-field-head">
                    <label for="editDisplayNameInput" class="profile-edit-label">Tên hiển thị</label>
                  </div>
                  <input id="editDisplayNameInput" type="text" class="profile-edit-input" maxlength="60"
                    placeholder="Nhập tên của bạn" value="${escapeHtml(u ? (u.display_name || "") : "")}" ${!u ? "disabled" : ""} />
                </div>

                <div>
                  <div class="profile-field-head">
                    <label for="editBioInput" class="profile-edit-label">Giới thiệu</label>
                    <span class="profile-optional-tag">Không bắt buộc</span>
                  </div>
                  <textarea id="editBioInput" class="profile-edit-textarea" maxlength="180" rows="4"
                    placeholder="Viết vài dòng về bạn hoặc việc bạn đang làm..." ${!u ? "disabled" : ""}>${escapeHtml(initialBio)}</textarea>
                  <div id="profileBioCounter" class="profile-char-counter">${initialBio.length}/180</div>
                </div>

                <div class="profile-main-footer">
                  <span class="profile-footer-note">${u ? "Thay đổi sẽ được lưu vào tài khoản của bạn." : "Đăng nhập để lưu thông tin hồ sơ cá nhân."}</span>
                  ${u
                    ? `<button type="submit" id="saveProfileBtn" class="profile-save-btn"><span>Lưu thay đổi</span><span aria-hidden="true">→</span></button>`
                    : `<button type="button" id="profileOpenLoginBtn" class="profile-save-btn"><span>Đăng nhập ngay</span><span aria-hidden="true">→</span></button>`}
                </div>
              </form>
            </div>
          </div>
        `;

        const splitCloseBtn = document.getElementById("profileSplitCloseBtn");
        if (splitCloseBtn) {
          splitCloseBtn.addEventListener("click", () => profileModal.classList.add("hidden"));
        }

        if (!u) {
          const goLoginBtn = document.getElementById("profileOpenLoginBtn");
          if (goLoginBtn) {
            goLoginBtn.addEventListener("click", () => {
              profileModal.classList.add("hidden");
              sessionStorage.removeItem(AUTH_GUEST_KEY);
              setAuthMode("login");
              overlay.classList.remove("hidden");
            });
          }
        } else {
          const editForm = document.getElementById("profileEditForm");
          const nameInput = document.getElementById("editDisplayNameInput");
          const bioInput = document.getElementById("editBioInput");
          const bioCounter = document.getElementById("profileBioCounter");
          const saveBtn = document.getElementById("saveProfileBtn");
          const bName = document.getElementById("profileBannerName");
          const bAv = document.getElementById("profileBannerAvatar");

          if (nameInput) {
            nameInput.addEventListener("input", () => {
              const liveName = nameInput.value.trim() || u.username;
              if (bName) bName.textContent = liveName;
              if (bAv) bAv.textContent = liveName.charAt(0).toUpperCase() || "U";
            });
          }
          if (bioInput && bioCounter) {
            bioInput.addEventListener("input", () => {
              bioCounter.textContent = `${bioInput.value.length}/180`;
            });
          }
          if (editForm) {
            editForm.addEventListener("submit", async (ev) => {
              ev.preventDefault();
              if (saveBtn) saveBtn.disabled = true;
              try {
                const res = await fetch("/api/auth/profile", {
                  method: "PATCH",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({
                    display_name: nameInput ? nameInput.value : "",
                    bio: bioInput ? bioInput.value : "",
                  }),
                });
                const data = await res.json();
                if (!res.ok) throw new Error(data.detail || "Không thể cập nhật hồ sơ.");
                localStorage.setItem(AUTH_USER_KEY, JSON.stringify(data.user));
                updateUserPill(data.user);
                const newShown = (data.user.display_name || "").trim() || data.user.username;
                if (bName) bName.textContent = newShown;
                if (bAv) bAv.textContent = newShown.charAt(0).toUpperCase() || "U";
                showToast("Đã cập nhật thông tin tài khoản!");
              } catch (err) {
                showToast(err.message || "Lỗi cập nhật thông tin.");
              } finally {
                if (saveBtn) saveBtn.disabled = false;
              }
            });
          }
        }
      }
      profileModal.classList.remove("hidden");
    });
  }

  if (profileLogoutBtn) {
    profileLogoutBtn.addEventListener("click", async () => {
      closeProfileMenu();
      const tok = localStorage.getItem(AUTH_TOKEN_KEY);
      if (tok) {
        try {
          await _nativeFetch("/api/auth/logout", {
            method: "POST",
            headers: { Authorization: `Bearer ${tok}` },
          });
        } catch (_) {}
      }
      localStorage.removeItem(AUTH_TOKEN_KEY);
      localStorage.removeItem(AUTH_USER_KEY);
      resetChatSessionsForUser(null, { clearPrevStorage: true });
      updateUserPill(null);
      if (tok) showToast("Đã đăng xuất.");
      sessionStorage.removeItem(AUTH_GUEST_KEY);
      setAuthMode("login");
      overlay.classList.remove("hidden");
    });
  }

  // Verify existing session on boot
  const savedTok = localStorage.getItem(AUTH_TOKEN_KEY);
  if (savedTok) {
    try {
      const meRes = await _nativeFetch("/api/auth/me", {
        headers: { Authorization: `Bearer ${savedTok}` },
      });
      if (meRes.ok) {
        const meData = await meRes.json();
        if (meData.authenticated && meData.user) {
          const prevUid = state.user && (state.user.id || state.user.username) ? String(state.user.id || state.user.username).trim() : "guest";
          const nextUid = meData.user && (meData.user.id || meData.user.username) ? String(meData.user.id || meData.user.username).trim() : "guest";
          localStorage.setItem(AUTH_USER_KEY, JSON.stringify(meData.user));
          updateUserPill(meData.user);
          if (prevUid !== nextUid) {
            resetChatSessionsForUser(meData.user, { clearPrevStorage: false });
          }
          overlay.classList.add("hidden");
          return;
        }
      }
    } catch (_) {}
    localStorage.removeItem(AUTH_TOKEN_KEY);
    localStorage.removeItem(AUTH_USER_KEY);
    resetChatSessionsForUser(null, { clearPrevStorage: true });
  }

  updateUserPill(null);
  if (sessionStorage.getItem(AUTH_GUEST_KEY) !== "1") {
    setAuthMode("login");
    overlay.classList.remove("hidden");
  }
}

// ==========================================================================
// RAG Head-to-Head Evaluation Dashboard (JSON/JSONL Datasets & Conditional Metrics)
// ==========================================================================
const ragEvalState = {
  subtab: "rag",
  profiles: [],
  formatGuide: null,
  datasets: [],
  runs: [],
  activeRun: null,
  selectedDocIds: null, // null -> default to currently enabled docs
  itemFilter: "all",
  isRunning: false,
};

const RAG_METRIC_META = [
  { key: "pass_rate", label: "Tỷ lệ trả lời đạt (Pass Rate)", desc: "Trả lời đúng tài liệu, đủ ý chính và không trộn nguồn", unit: "pct", higherIsBetter: true },
  { key: "recall_at_5", label: "Tìm đúng tài liệu (Recall@5)", desc: "Tìm thấy tài liệu chuẩn trong 5 kết quả truy xuất đầu tiên", unit: "pct", higherIsBetter: true },
  { key: "mrr", label: "Thứ hạng trung bình (MRR)", desc: "Đo xem tài liệu đúng xuất hiện ở vị trí cao cỡ nào (100% = hạng 1)", unit: "pct", higherIsBetter: true },
  { key: "ndcg_at_5", label: "Chất lượng xếp hạng (nDCG@5)", desc: "Đánh giá độ chuẩn xác thứ tự xếp hạng trong Top 5", unit: "pct", higherIsBetter: true },
  { key: "cross_doc_contamination_rate", label: "Tỷ lệ trộn thông tin giữa tài liệu", desc: "Trích dẫn lẫn đoạn từ tài liệu khác ngoài nhãn chuẩn (càng thấp càng tốt)", unit: "pct", higherIsBetter: false },
  { key: "required_fact_recall", label: "Độ đủ ý chính (Fact Recall)", desc: "Tỷ lệ số liệu / thông tin bắt buộc xuất hiện trong câu trả lời", unit: "pct", higherIsBetter: true },
  { key: "token_f1", label: "Độ khớp từ vựng (Token F1)", desc: "Mức độ trùng lặp từ giữa câu trả lời và đáp án tham chiếu", unit: "pct", higherIsBetter: true },
  { key: "exact_match", label: "Khớp hoàn toàn (Exact Match)", desc: "Câu trả lời trùng khớp nguyên văn 100% với đáp án mẫu", unit: "pct", higherIsBetter: true },
  { key: "refusal_precision", label: "Từ chối đúng (Refusal Precision)", desc: "Trong các lần hệ thống từ chối, bao nhiêu % đúng là câu ngoài phạm vi", unit: "pct", higherIsBetter: true },
  { key: "refusal_recall", label: "Chặn câu ngoài phạm vi (Refusal Recall)", desc: "Tỷ lệ câu hỏi không có trong tài liệu được hệ thống từ chối đúng", unit: "pct", higherIsBetter: true },
  { key: "latency_p50_ms", label: "Độ trễ trung vị (p50)", desc: "Thời gian xử lý điển hình của 50% câu hỏi (ms)", unit: "ms", higherIsBetter: false },
  { key: "latency_p95_ms", label: "Độ trễ chậm nhất (p95)", desc: "Ngưỡng thời gian của 95% câu hỏi (ms)", unit: "ms", higherIsBetter: false },
  { key: "output_tokens_avg", label: "Số lượng Token đầu ra TB / câu", desc: "Trung bình số BPE token câu trả lời sạch tạo ra mỗi câu hỏi", unit: "tokens", higherIsBetter: false },
  { key: "output_tokens_p50", label: "Token đầu ra trung vị (p50)", desc: "Số BPE token đầu ra điển hình của 50% câu trả lời", unit: "tokens", higherIsBetter: false },
  { key: "output_tokens_total", label: "Tổng số lượng Token đầu ra", desc: "Tổng số BPE token đầu ra trên toàn bộ câu hỏi của tập tài liệu", unit: "tokens", higherIsBetter: false },
];

const RAG_ERROR_LABELS = {
  cross_doc_leakage: "Trộn thông tin đa tài liệu",
  retrieval_miss: "Truy xuất trượt tài liệu chuẩn",
  incomplete_answer: "Thiếu dữ kiện bắt buộc (Fact Recall < 50%)",
  false_refusal: "Từ chối nhầm câu có căn cứ",
  missed_refusal: "Không từ chối câu ngoài phạm vi",
  low_answer_overlap: "Độ khớp câu trả lời thấp (Token F1 < 30%)",
  section_miss: "Không khớp mục tham chiếu",
};

function formatRagMetricVal(val, unit) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
  const num = Number(val);
  if (unit === "ms") return `${num.toFixed(1)} ms`;
  if (unit === "tokens") {
    return Math.abs(num - Math.round(num)) < 1e-6
      ? `${Math.round(num).toLocaleString("vi-VN")} tok`
      : `${num.toFixed(1)} tok`;
  }
  return `${(num * 100).toFixed(2)}%`;
}

function formatRagDelta(delta, unit) {
  if (delta === null || delta === undefined || Number.isNaN(Number(delta))) {
    return { text: "—", cls: "delta-flat", badgeCls: "", bigCls: "" };
  }
  const num = Number(delta);
  if (Math.abs(num) < 1e-6) {
    return { text: "0", cls: "delta-flat", badgeCls: "", bigCls: "" };
  }
  const isPos = num > 0;
  const prefix = isPos ? "▲ +" : "▼ ";
  let text = "";
  if (unit === "ms") text = `${prefix}${num.toFixed(1)} ms`;
  else if (unit === "tokens") {
    text = Math.abs(num - Math.round(num)) < 1e-6
      ? `${prefix}${Math.round(num).toLocaleString("vi-VN")} tok`
      : `${prefix}${num.toFixed(1)} tok`;
  } else text = `${prefix}${(num * 100).toFixed(2)} pp`;
  return {
    text,
    cls: isPos ? "delta-pos" : "delta-neg",
    badgeCls: isPos ? "pos" : "neg",
    bigCls: isPos ? "pos" : "neg",
  };
}

function initRagEvalDashboard() {
  const benchRagPanel = $("benchRagPanel");
  const benchTrainPanel = $("benchTrainPanel");
  const subtabBtns = Array.from(document.querySelectorAll(".bench-subtab-btn"));

  const statusPill = $("ragEvalStatusPill");
  const datasetSelect = $("ragDatasetSelect");
  const quickDeviceFileBtn = $("ragQuickDeviceFileBtn");
  const quickDeviceFileInput = $("ragQuickDeviceFileInput");
  const deleteDatasetBtn = $("ragDeleteDatasetBtn");
  const datasetSummary = $("ragDatasetSummary");
  const profileSelect = $("ragProfileSelect");
  const profileDesc = $("ragProfileDesc");
  const topKSelect = $("ragTopKSelect");
  const docScopeSelect = $("ragDocScopeSelect");
  const docChecklist = $("ragDocChecklist");
  const docCheckTools = $("ragDocCheckTools");
  const selectEnabledDocsBtn = $("ragSelectEnabledDocsBtn");
  const selectAllDocsBtn = $("ragSelectAllDocsBtn");
  const benchmarkCorpusNote = $("ragBenchmarkCorpusNote");
  const runEvalBtn = $("ragRunEvalBtn");
  const runStatus = $("ragRunStatus");
  const savedRunsList = $("ragSavedRunsList");
  const savedRunsCount = $("ragSavedRunsCount");

  const toggleAddDatasetBtn = $("ragToggleAddDatasetBtn");
  const addDatasetCard = $("ragAddDatasetCard");
  const closeAddDatasetBtn = $("ragCloseAddDatasetBtn");
  const datasetFileInput = $("ragDatasetFileInput");
  const uploadDatasetFileBtn = $("ragUploadDatasetFileBtn");
  const fillSampleJsonBtn = $("ragFillSampleJsonBtn");
  const fillSampleJsonlBtn = $("ragFillSampleJsonlBtn");
  const newDsName = $("ragNewDsName");
  const newDsDesc = $("ragNewDsDesc");
  const newDsScope = $("ragNewDsScope");
  const newDsText = $("ragNewDsText");
  const addDsError = $("ragAddDsError");
  const saveDatasetBtn = $("ragSaveDatasetBtn");
  const saveAndRunBtn = $("ragSaveAndRunBtn");

  const scrollGuideBtn = $("ragScrollGuideBtn");
  const refreshMetaBtn = $("ragRefreshMetaBtn");
  const resultsWrap = $("ragEvalResultsWrap");
  const deepDiveWrap = $("ragDeepDiveWrap");
  const fallbackAlert = $("ragFallbackAlert");
  const sameCorpusBanner = $("ragSameCorpusBanner");
  const chartAccuracyBox = $("ragChartAccuracy");
  const chartTokensBox = $("ragChartTokens");
  const chartsSubtitle = $("ragChartsSubtitle");
  const table1Title = $("ragTable1Title");
  const runHeaderMeta = $("ragRunHeaderMeta");
  const runDurationBadge = $("ragRunDurationBadge");
  const configsBox = $("ragConfigsBox");
  const sharedDocsBox = $("ragSharedDocsBox");
  const kpiGrid = $("ragKpiGrid");
  const passCriteriaNote = $("ragPassCriteriaNote");
  const deviceResultFileBadge = $("ragDeviceResultFileBadge");
  const metricsTableBody = $("ragMetricsTableBody");
  const bucketTableWrap = $("ragBucketTableWrap");
  const refusalErrorBox = $("ragRefusalErrorBox");
  const itemFilterBar = $("ragItemFilterBar");
  const itemsTableBody = $("ragItemsTableBody");

  const allSuiteMeta = $("ragAllSuiteMeta");
  const allSuiteFileBadge = $("ragAllSuiteFileBadge");
  const suiteSampleSelect = $("ragSuiteSampleSelect");
  const runAllSuiteBtn = $("ragRunAllSuiteBtn");
  const allSuiteStatus = $("ragAllSuiteStatus");
  const allSuiteConfigStrip = $("ragAllSuiteConfigStrip");
  const allSuiteEmpty = $("ragAllSuiteEmpty");
  const allSuiteContent = $("ragAllSuiteContent");
  const allMetricsTableBody = $("ragAllMetricsTableBody");
  const allPerDatasetBody = $("ragAllPerDatasetBody");

  const formatGuideCard = $("ragFormatGuideCard");
  const formatGuideFields = $("ragFormatGuideFields");
  const sampleJsonPre = $("ragSampleJsonPre");
  const sampleJsonlPre = $("ragSampleJsonlPre");
  const copySampleJsonBtn = $("ragCopySampleJsonBtn");
  const copySampleJsonlBtn = $("ragCopySampleJsonlBtn");
  const downloadSampleJsonBtn = $("ragDownloadSampleJsonBtn");
  const downloadSampleJsonlBtn = $("ragDownloadSampleJsonlBtn");

  const ragItemModal = $("ragItemModal");
  const ragItemModalTitle = $("ragItemModalTitle");
  const ragItemModalSub = $("ragItemModalSub");
  const ragItemModalBody = $("ragItemModalBody");
  const closeRagItemModalBtn = $("closeRagItemModalBtn");

  if (!benchRagPanel || !datasetSelect) return;

  const benchAlgoPanel = $("benchAlgoPanel");

  function setBenchSubtab(tab) {
    ragEvalState.subtab = tab === "train" ? "train" : (tab === "algo" ? "algo" : "rag");
    const isRag = ragEvalState.subtab === "rag";
    const isAlgo = ragEvalState.subtab === "algo";
    const isTrain = ragEvalState.subtab === "train";
    benchRagPanel.classList.toggle("hidden", !isRag);
    if (benchAlgoPanel) benchAlgoPanel.classList.toggle("hidden", !isAlgo);
    if (benchTrainPanel) benchTrainPanel.classList.toggle("hidden", !isTrain);
    subtabBtns.forEach((b) => {
      const act = b.getAttribute("data-bench-subtab") === ragEvalState.subtab;
      b.classList.toggle("active", act);
      b.setAttribute("aria-selected", String(act));
    });
    if (isTrain) fetchBenchmarkCompare();
    if (isAlgo && window._hopeStudyStudio && typeof window._hopeStudyStudio.loadDashboardAlgorithmMap === "function") {
      window._hopeStudyStudio.loadDashboardAlgorithmMap();
    }
  }

  subtabBtns.forEach((btn) => {
    btn.addEventListener("click", () => setBenchSubtab(btn.getAttribute("data-bench-subtab")));
  });

  function showAddError(msg) {
    if (!addDsError) return;
    if (!msg) {
      addDsError.textContent = "";
      addDsError.classList.add("hidden");
    } else {
      addDsError.textContent = msg;
      addDsError.classList.remove("hidden");
    }
  }

  function renderDocChecklist() {
    if (!docChecklist || !docScopeSelect) return;
    const isActiveKb = docScopeSelect.value === "active_kb";
    docChecklist.classList.toggle("hidden", !isActiveKb);
    if (docCheckTools) docCheckTools.classList.toggle("hidden", !isActiveKb);
    if (benchmarkCorpusNote) benchmarkCorpusNote.classList.toggle("hidden", isActiveKb);
    if (!isActiveKb) return;

    const docs = state.documents || [];
    if (docs.length === 0) {
      docChecklist.innerHTML = `<div class="rag-empty-hint">Chưa có tài liệu nào trong Kho tài liệu. Hãy tải lên PDF/Word ở thanh bên trái hoặc chọn Corpus mẫu 5 tài liệu.</div>`;
      return;
    }

    if (ragEvalState.selectedDocIds === null) {
      ragEvalState.selectedDocIds = new Set(docs.filter((d) => d.enabled).map((d) => d.doc_id));
      if (ragEvalState.selectedDocIds.size === 0) {
        ragEvalState.selectedDocIds = new Set(docs.map((d) => d.doc_id));
      }
    } else {
      const validIds = new Set(docs.map((d) => d.doc_id));
      ragEvalState.selectedDocIds = new Set([...ragEvalState.selectedDocIds].filter((id) => validIds.has(id)));
    }

    docChecklist.innerHTML = "";
    docs.forEach((doc) => {
      const row = document.createElement("div");
      row.className = "rag-doc-check-item";
      const lbl = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = ragEvalState.selectedDocIds.has(doc.doc_id);
      cb.addEventListener("change", () => {
        if (cb.checked) ragEvalState.selectedDocIds.add(doc.doc_id);
        else ragEvalState.selectedDocIds.delete(doc.doc_id);
      });
      const nameSpan = document.createElement("span");
      nameSpan.className = "rag-doc-check-name";
      nameSpan.textContent = doc.name;
      nameSpan.title = `${doc.name} (${doc.doc_id})`;
      lbl.appendChild(cb);
      lbl.appendChild(nameSpan);

      const meta = document.createElement("span");
      meta.className = "rag-doc-check-meta";
      meta.textContent = `${doc.num_chunks} đoạn${doc.enabled ? " • bật" : ""}`;
      row.appendChild(lbl);
      row.appendChild(meta);
      docChecklist.appendChild(row);
    });
  }

  window._syncRagEvalDocChecklist = renderDocChecklist;

  if (selectEnabledDocsBtn) {
    selectEnabledDocsBtn.addEventListener("click", () => {
      ragEvalState.selectedDocIds = new Set((state.documents || []).filter((d) => d.enabled).map((d) => d.doc_id));
      renderDocChecklist();
    });
  }
  if (selectAllDocsBtn) {
    selectAllDocsBtn.addEventListener("click", () => {
      ragEvalState.selectedDocIds = new Set((state.documents || []).map((d) => d.doc_id));
      renderDocChecklist();
    });
  }
  if (docScopeSelect) {
    docScopeSelect.addEventListener("change", renderDocChecklist);
  }

  function renderDatasetSummary() {
    const ds = ragEvalState.datasets.find((d) => d.dataset_id === datasetSelect.value);
    if (!ds) {
      datasetSummary.textContent = "Chưa có dataset nào được chọn.";
      if (deleteDatasetBtn) deleteDatasetBtn.classList.add("hidden");
      return;
    }
    if (deleteDatasetBtn) deleteDatasetBtn.classList.toggle("hidden", ds.source !== "custom");
    const avail = ds.available_metrics || {};
    const lc = ds.label_counts || {};
    const pills = [
      { k: "pass_rate", t: `Pass (${lc.pass_labeled || 0})` },
      { k: "recall_at_5", t: `Recall@5/MRR/nDCG (${lc.retrieval_labeled || 0})` },
      { k: "cross_doc_contamination_rate", t: `Trộn tài liệu (${lc.doc_labeled || 0})` },
      { k: "token_f1", t: `F1/EM (${lc.answer_labeled || 0})` },
      { k: "required_fact_recall", t: `Fact Recall (${lc.facts_labeled || 0})` },
      { k: "refusal_precision", t: `Refusal P/R (${lc.refusal_positives || 0} OOS)` },
      { k: "latency_p50_ms", t: `Latency p50/p95 (${ds.total_queries || 0})` },
    ];
    const pillsHtml = pills
      .map((p) => `<span class="rag-metric-pill ${avail[p.k] ? "on" : ""}">${avail[p.k] ? "✓" : "N/A"} ${escapeHtml(p.t)}</span>`)
      .join("");
    datasetSummary.innerHTML = `
      <div><strong>${escapeHtml(ds.name)}</strong> • ${ds.total_queries} câu hỏi (${escapeHtml((ds.format || "json").toUpperCase())}, ${ds.source === "builtin" ? "mẫu sẵn" : "thủ công"})</div>
      ${ds.description ? `<div style="margin-top:2px;color:var(--text-muted);">${escapeHtml(ds.description)}</div>` : ""}
      <div class="rag-metric-pills">${pillsHtml}</div>
    `;
  }

  function renderProfileDesc() {
    const p = ragEvalState.profiles.find((x) => x.id === profileSelect.value);
    if (profileDesc) {
      profileDesc.textContent = p ? p.description : "";
    }
  }

  function renderFormatGuide() {
    const g = ragEvalState.formatGuide;
    if (!g) return;
    if (formatGuideFields && Array.isArray(g.fields)) {
      const rows = g.fields
        .map((f) => {
          const unlocks = (f.unlocks_metrics || []).length
            ? f.unlocks_metrics.map((m) => `<code>${escapeHtml(m)}</code>`).join(", ")
            : "<span style='color:var(--text-muted)'>Tùy chọn</span>";
          const reqBadge = f.required
            ? `<span class="kpi-status-badge ok">Bắt buộc</span>`
            : `<span class="kpi-status-badge">Tùy chọn</span>`;
          return `
            <tr>
              <td style="text-align:left;"><code>${escapeHtml(f.name)}</code></td>
              <td style="text-align:left;">${escapeHtml(f.type)} • ${reqBadge}</td>
              <td style="text-align:left;">${unlocks}</td>
              <td style="text-align:left;font-family:var(--font-sans);">${escapeHtml(f.description)}</td>
            </tr>
          `;
        })
        .join("");
      formatGuideFields.innerHTML = `
        <table class="bench-table">
          <thead>
            <tr>
              <th style="text-align:left;">Trường dữ liệu</th>
              <th style="text-align:left;">Kiểu / Yêu cầu</th>
              <th style="text-align:left;">Mở khóa chỉ số</th>
              <th style="text-align:left;">Mô tả</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }
    if (sampleJsonPre) sampleJsonPre.textContent = g.sample_json || "";
    if (sampleJsonlPre) sampleJsonlPre.textContent = g.sample_jsonl || "";
  }

  function renderSavedRuns() {
    const runs = ragEvalState.runs || [];
    if (savedRunsCount) savedRunsCount.textContent = `${runs.length}`;
    if (!savedRunsList) return;
    if (runs.length === 0) {
      savedRunsList.innerHTML = `<span class="rag-empty-inline">Chưa có phiên nào được lưu — bấm "Chạy đối chiếu" để tạo phiên đầu tiên.</span>`;
      return;
    }
    savedRunsList.innerHTML = "";
    runs.forEach((r) => {
      const active = ragEvalState.activeRun && ragEvalState.activeRun.run_id === r.run_id;
      const pill = document.createElement("div");
      pill.className = "rag-run-pill" + (active ? " active" : "");
      const h = r.headline || {};
      const passStr =
        h.baseline_pass_rate != null && h.improved_pass_rate != null
          ? ` • ${(h.baseline_pass_rate * 100).toFixed(0)}%→${(h.improved_pass_rate * 100).toFixed(0)}%`
          : "";
      const txt = document.createElement("span");
      txt.textContent = `${r.dataset_name || r.run_id} (${r.total_queries} câu${passStr})`;
      pill.appendChild(txt);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "rag-run-pill-del";
      delBtn.title = "Xóa phiên đã lưu này";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        try {
          const res = await fetch(`/api/rag-eval/runs/${encodeURIComponent(r.run_id)}`, { method: "DELETE" });
          if (res.ok) {
            const d = await res.json();
            ragEvalState.runs = d.runs || [];
            if (ragEvalState.activeRun && ragEvalState.activeRun.run_id === r.run_id) {
              ragEvalState.activeRun = null;
              if (resultsWrap) resultsWrap.classList.add("hidden");
              if (deepDiveWrap) deepDiveWrap.classList.add("hidden");
            }
            renderSavedRuns();
            showToast("Đã xóa phiên đối chiếu.");
          }
        } catch (err) {
          showToast(`Lỗi xóa phiên: ${err.message}`);
        }
      });
      pill.appendChild(delBtn);
      pill.addEventListener("click", () => loadSavedRun(r.run_id));
      savedRunsList.appendChild(pill);
    });
  }

  function openItemDetailModal(row) {
    if (!ragItemModal || !ragItemModalBody) return;
    if (ragItemModalTitle) ragItemModalTitle.textContent = `[${row.id}] Chi tiết đối chiếu Bản gốc vs Bản cải tiến`;
    if (ragItemModalSub) {
      const srLabel = row.should_refuse === true ? "Ngoài phạm vi (Phải từ chối)" : row.should_refuse === false ? "Có căn cứ trong tài liệu" : "Không có nhãn should_refuse";
      ragItemModalSub.textContent = `${row.bucket ? `Nhóm: ${row.bucket} • ` : ""}${srLabel}`;
    }

    const renderSide = (title, cls, side) => {
      const statusPill =
        side.passed === true
          ? `<span class="rag-outcome-pill pass">ĐẠT</span>`
          : side.passed === false
            ? `<span class="rag-outcome-pill fail">CHƯA ĐẠT (${escapeHtml(RAG_ERROR_LABELS[side.error_type] || side.error_type || "lỗi")})</span>`
            : `<span class="rag-outcome-pill unlabeled">Chưa có nhãn chấm</span>`;
      const cits = (side.citations || [])
        .map((c, idx) => `<li>[${idx + 1}] <strong>${escapeHtml(c.doc_name || c.doc_id)}</strong> — ${escapeHtml(c.section || "Tổng quan")}</li>`)
        .join("");
      const factsInfo =
        side.required_fact_recall != null
          ? `<div class="rag-cell-sub">Fact Recall: <strong>${(side.required_fact_recall * 100).toFixed(1)}%</strong>${(side.missing_facts || []).length ? ` • Thiếu: ${escapeHtml(side.missing_facts.join(", "))}` : ""}</div>`
          : "";
      return `
        <div class="rag-compare-pane ${cls}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <strong>${escapeHtml(title)}</strong>
            ${statusPill}
          </div>
          <div class="rag-cell-sub">
            Chế độ: <code>${escapeHtml(side.retrieval_mode || "—")}</code> • Trễ: <strong>${side.latency_ms} ms</strong> • Token đầu ra: <strong>${side.output_tokens ?? "—"} tok</strong>${side.output_words != null ? ` (${side.output_words} từ)` : ""} • Từ chối: ${side.refused ? "Có" : "Không"}
            ${side.recall_at_5 != null ? ` • Recall@5: ${(side.recall_at_5 * 100).toFixed(0)}%` : ""}
            ${side.contaminated != null ? ` • Trộn TL: ${side.contaminated ? "Có" : "Không"}` : ""}
            ${side.token_f1 != null ? ` • F1: ${(side.token_f1 * 100).toFixed(1)}%` : ""}
          </div>
          ${factsInfo}
          <div class="rag-answer-box">${escapeHtml(side.answer || "(Trống)")}</div>
          <div class="rag-cell-sub"><strong>Trích dẫn (${(side.citations || []).length}):</strong>${cits ? `<ul style="margin:4px 0 0 16px;padding:0;">${cits}</ul>` : " Không có"}</div>
        </div>
      `;
    };

    const goldMeta = [];
    if ((row.gold_doc_names || []).length || (row.gold_doc_ids || []).length) {
      goldMeta.push(`<div><strong>Tài liệu chuẩn:</strong> <code>${escapeHtml([...(row.gold_doc_names || []), ...(row.gold_doc_ids || [])].join(", "))}</code></div>`);
    }
    if ((row.required_facts || []).length) {
      goldMeta.push(`<div><strong>Required Facts:</strong> ${row.required_facts.map((f) => `<code>${escapeHtml(f)}</code>`).join(", ")}</div>`);
    }
    if (row.gold_answer) {
      goldMeta.push(`<div><strong>Câu trả lời chuẩn (gold_answer):</strong> ${escapeHtml(row.gold_answer)}</div>`);
    }

    ragItemModalBody.innerHTML = `
      <div class="rag-ds-summary">
        <div><strong>Câu hỏi:</strong> ${escapeHtml(row.query)}</div>
        ${goldMeta.join("")}
      </div>
      <div class="rag-compare-cols">
        ${renderSide("Bản gốc (Baseline)", "base", row.baseline || {})}
        ${renderSide("Bản cải tiến (Improved)", "imp", row.improved || {})}
      </div>
    `;
    ragItemModal.classList.remove("hidden");
  }

  if (closeRagItemModalBtn && ragItemModal) {
    closeRagItemModalBtn.addEventListener("click", () => ragItemModal.classList.add("hidden"));
    ragItemModal.addEventListener("click", (e) => {
      if (e.target === ragItemModal) ragItemModal.classList.add("hidden");
    });
  }

  function renderRunItems(run) {
    if (!itemsTableBody) return;
    const allItems = run.items || [];
    const filt = ragEvalState.itemFilter || "all";
    const filtered = allItems.filter((it) => {
      if (filt === "improved_win") return it.outcome_diff === "improved_win";
      if (filt === "baseline_win") return it.outcome_diff === "baseline_win";
      if (filt === "errors") return it.baseline?.passed === false || it.improved?.passed === false;
      return true;
    });

    if (filtered.length === 0) {
      itemsTableBody.innerHTML = `<tr><td colspan="5" class="bench-empty-cell">Không có câu hỏi nào khớp bộ lọc hiện tại.</td></tr>`;
      return;
    }

    const renderCompactSide = (s) => {
      const pill =
        s.passed === true
          ? `<span class="rag-outcome-pill pass">ĐẠT</span>`
          : s.passed === false
            ? `<span class="rag-outcome-pill fail">LỖI</span>`
            : `<span class="rag-outcome-pill unlabeled">${s.refused ? "Từ chối" : "Đã trả lời"}</span>`;
      const parts = [`${s.latency_ms} ms`];
      if (s.output_tokens != null) parts.push(`${s.output_tokens} tok`);
      if (s.recall_at_5 != null) parts.push(`R@5 ${(s.recall_at_5 * 100).toFixed(0)}%`);
      if (s.required_fact_recall != null) parts.push(`Fact ${(s.required_fact_recall * 100).toFixed(0)}%`);
      if (s.contaminated === true) parts.push("Trộn TL!");
      if (s.error_type) parts.push(RAG_ERROR_LABELS[s.error_type] || s.error_type);
      return `${pill}<div class="rag-cell-sub">${escapeHtml(parts.join(" • "))}</div>`;
    };

    itemsTableBody.innerHTML = "";
    filtered.forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><code>${escapeHtml(row.id)}</code></td>
        <td class="rag-cell-query">
          <div>${escapeHtml(row.query)}</div>
          ${row.bucket ? `<span class="rag-bucket-tag">${escapeHtml(row.bucket)}</span>` : ""}
          ${row.should_refuse === true ? `<span class="rag-bucket-tag">OOS (phải từ chối)</span>` : ""}
        </td>
        <td>${renderCompactSide(row.baseline || {})}</td>
        <td>${renderCompactSide(row.improved || {})}</td>
        <td><button type="button" class="mini-action-btn primary rag-item-detail-btn">Xem chi tiết</button></td>
      `;
      tr.querySelector(".rag-item-detail-btn")?.addEventListener("click", () => openItemDetailModal(row));
      itemsTableBody.appendChild(tr);
    });
  }

  function buildVisualMetricRows(metricsObj, totalCount) {
    return RAG_METRIC_META.map((meta) => {
      const entry = metricsObj[meta.key] || {
        applicable: false,
        labeled_count: 0,
        total_count: totalCount || 0,
        reason: "Thiếu nhãn chuẩn tương ứng",
      };
      if (!entry.applicable) {
        return `
          <tr>
            <td class="rag-metric-name-cell">
              <div class="rag-metric-title">${escapeHtml(meta.label)}</div>
              <div class="rag-metric-explain">${escapeHtml(meta.desc || "")}</div>
            </td>
            <td style="text-align:left;">
              <span class="rag-na-tag">N/A — Không tính</span>
              <span class="rag-na-reason">${escapeHtml(entry.reason || "Thiếu nhãn chuẩn tương ứng")}</span>
            </td>
            <td>0/${entry.total_count || 0}</td>
            <td><span class="rag-delta-pill delta-flat">—</span></td>
          </tr>
        `;
      }
      const bVal = Number(entry.baseline || 0);
      const iVal = Number(entry.improved || 0);
      let bPct = 0;
      let iPct = 0;
      if (meta.unit === "ms" || meta.unit === "tokens") {
        const mx = Math.max(bVal, iVal, 1);
        bPct = Math.min(100, (bVal / mx) * 100);
        iPct = Math.min(100, (iVal / mx) * 100);
      } else {
        bPct = Math.max(0, Math.min(100, bVal * 100));
        iPct = Math.max(0, Math.min(100, iVal * 100));
      }
      // Khi hai bên bằng nhau (kể cả cùng bằng 0), vẫn hiển thị rõ cả thanh vàng và thanh xanh cân bằng nhau
      if (bPct === 0 && iPct === 0) {
        bPct = 8;
        iPct = 8;
      }
      const dObj = formatRagDelta(entry.delta, meta.unit);
      return `
        <tr>
          <td class="rag-metric-name-cell">
            <div class="rag-metric-title">${escapeHtml(meta.label)}</div>
            <div class="rag-metric-explain">${escapeHtml(meta.desc || "")}</div>
          </td>
          <td>
            <div class="rag-bar-compare">
              <div class="rag-bar-line">
                <span class="rag-bar-tag">Bản gốc</span>
                <div class="rag-mini-track"><div class="rag-mini-fill base" style="width:${bPct.toFixed(1)}%"></div></div>
                <span class="rag-bar-num">${escapeHtml(formatRagMetricVal(entry.baseline, meta.unit))}</span>
              </div>
              <div class="rag-bar-line">
                <span class="rag-bar-tag">Cải tiến</span>
                <div class="rag-mini-track"><div class="rag-mini-fill imp" style="width:${iPct.toFixed(1)}%"></div></div>
                <span class="rag-bar-num">${escapeHtml(formatRagMetricVal(entry.improved, meta.unit))}</span>
              </div>
            </div>
          </td>
          <td>${entry.labeled_count}/${entry.total_count}</td>
          <td><span class="rag-delta-pill ${dObj.cls}">${escapeHtml(dObj.text)}</span></td>
        </tr>
      `;
    }).join("");
  }

  function renderRunReport(run) {
    if (!run || !resultsWrap) return;
    ragEvalState.activeRun = run;
    resultsWrap.classList.remove("hidden");
    if (deepDiveWrap) deepDiveWrap.classList.remove("hidden");

    const ds = run.dataset || {};
    const prof = run.profile || {};
    if (table1Title) {
      table1Title.textContent = `So sánh trên: ${ds.name || "Dataset đã chọn"} (${ds.total_queries || 0} câu)`;
    }
    if (runHeaderMeta) {
      const when = run.created_at ? new Date(run.created_at).toLocaleString("vi-VN") : "";
      runHeaderMeta.textContent = `Chế độ: ${prof.short_name || prof.id || "—"} • ${(run.documents || []).length} tài liệu dùng chung • Đo lúc ${when}`;
    }
    if (runDurationBadge) {
      runDurationBadge.textContent = `Thời gian đo: ${run.duration_sec ?? 0}s`;
    }

    // Friendly plain-Vietnamese fallback notice if checkpoint is missing
    if (fallbackAlert) {
      const ic = run.configs?.improved || {};
      if (ic.embed_fallback_reason || ic.heads_fallback_reason) {
        fallbackAlert.classList.remove("hidden");
        fallbackAlert.innerHTML =
          `<strong>Lưu ý trạng thái mô hình:</strong> Máy hiện chưa có tệp checkpoint <code>checkpoints/struct_hope_sft/best.pt</code> nên Bản cải tiến đang chạy ở chế độ <strong>Hybrid RRF 4 kênh + luật kiểm chứng</strong> (chưa bật Struct-HOPE embedding và 5 Heads H1–H5). Sau khi huấn luyện xong <code>best.pt</code>, nhấn <strong>Chạy đối chiếu</strong> để đo đầy đủ sức mạnh của Bản cải tiến.`;
      } else {
        fallbackAlert.classList.add("hidden");
      }
    }

    // 1. Explicit two configs side-by-side (inside Technical Accordion)
    const fmtHeadStatus = (active, requested) =>
      active ? "BẬT (active)" : requested ? "Yêu cầu bật (thiếu ckpt)" : "TẮT";
    const renderCfgCard = (cls, cfg) => {
      const warnLines = [];
      if (cfg.embed_fallback_reason) warnLines.push(`Fallback embedding: ${cfg.embed_fallback_reason}`);
      if (cfg.heads_fallback_reason) warnLines.push(`Fallback 5 Heads: ${cfg.heads_fallback_reason}`);
      const fbWarn = warnLines.length
        ? `<div class="rag-na-reason" style="color:#f59e0b;">${warnLines.map((w) => escapeHtml(w)).join("<br/>")}</div>`
        : "";
      return `
        <div class="rag-cfg-card ${cls}">
          <div class="rag-cfg-title">${escapeHtml(cfg.label || cls)}</div>
          <div class="rag-cfg-kv">
            <span class="rag-cfg-k">Embed Backend</span><span class="rag-cfg-v">${escapeHtml(cfg.actual_embed_backend)} (${escapeHtml(cfg.embed_device)})</span>
            <span class="rag-cfg-k">Embed Model</span><span class="rag-cfg-v">${escapeHtml(cfg.embed_model)}</span>
            <span class="rag-cfg-k">Retrieval Engine</span><span class="rag-cfg-v">${escapeHtml(cfg.retrieval_engine)}</span>
            <span class="rag-cfg-k">Section Routing</span><span class="rag-cfg-v">${cfg.section_routing ? "BẬT (Small-to-Big)" : "TẮT"}</span>
            <span class="rag-cfg-k">Out-of-Scope Guard</span><span class="rag-cfg-v">${cfg.out_of_scope_guard ? "BẬT" : "TẮT"}</span>
            <span class="rag-cfg-k">Head 1 (Contrastive)</span><span class="rag-cfg-v">${fmtHeadStatus(cfg.use_head1_active, cfg.use_head1_requested)}</span>
            <span class="rag-cfg-k">Head 2 (Structure)</span><span class="rag-cfg-v">${fmtHeadStatus(cfg.use_head2_active, cfg.use_head2_requested)}</span>
            <span class="rag-cfg-k">Head 3 (Rerank/Refusal)</span><span class="rag-cfg-v">${fmtHeadStatus(cfg.use_head3_active, cfg.use_head3_requested)}</span>
            <span class="rag-cfg-k">Head 4 (DocRouter)</span><span class="rag-cfg-v">${fmtHeadStatus(cfg.use_head4_active, cfg.use_head4_requested)}</span>
            <span class="rag-cfg-k">Head 5 (AnswerSpan)</span><span class="rag-cfg-v">${fmtHeadStatus(cfg.use_head5_active, cfg.use_head5_requested)}</span>
            <span class="rag-cfg-k">Head 6 (Polarity)</span><span class="rag-cfg-v">${fmtHeadStatus(cfg.use_head6_active, cfg.use_head6_requested)}</span>
            <span class="rag-cfg-k">Vector Store / Top-K</span><span class="rag-cfg-v">${escapeHtml(cfg.vector_store_backend)} • Top-${cfg.top_k} • Init ${cfg.setup_ms} ms</span>
          </div>
          ${fbWarn}
        </div>
      `;
    };
    if (configsBox && run.configs) {
      configsBox.innerHTML =
        renderCfgCard("base", run.configs.baseline || {}) +
        renderCfgCard("imp", run.configs.improved || {});
    }
    if (sharedDocsBox) {
      const docs = run.documents || [];
      const docChips = docs.map((d) => `<code>${escapeHtml(d.name)}</code> (${d.num_chunks} đoạn)`).join(" • ");
      sharedDocsBox.innerHTML = `<strong>Tập tài liệu chung (${docs.length} tài liệu):</strong> ${docChips || "—"}`;
    }

    if (sameCorpusBanner) {
      const docs = run.documents || [];
      const ic = run.configs?.improved || {};
      const bc = run.configs?.baseline || {};
      const totalChunks = ic.total_chunks ?? docs.reduce((acc, d) => acc + Number(d.num_chunks || 0), 0);
      const activeHeadsCount = [
        ic.use_head1_active,
        ic.use_head2_active,
        ic.use_head3_active,
        ic.use_head4_active,
        ic.use_head5_active,
        ic.use_head6_active,
      ].filter(Boolean).length;
      const activeBadge = activeHeadsCount >= 6
        ? `<span class="rag-active-pill ok">Struct-HOPE + 6 Heads (H1–H6) ACTIVE</span>`
        : activeHeadsCount >= 5
          ? `<span class="rag-active-pill ok">Struct-HOPE v3.0 + 5 Heads (H1–H5) ACTIVE</span>`
          : ic.use_head2_active && ic.use_head3_active
            ? `<span class="rag-active-pill ok">Struct-HOPE + ${activeHeadsCount} Heads ACTIVE</span>`
            : `<span class="rag-active-pill warn">${escapeHtml(ic.actual_embed_backend || "hash")}</span>`;
      sameCorpusBanner.classList.remove("hidden");
      sameCorpusBanner.innerHTML = `
        <div class="rag-same-corpus-left">
          <span class="rag-same-corpus-tag">CÙNG 1 TẬP TÀI LIỆU</span>
          <span><strong>${docs.length} tài liệu</strong> (${totalChunks} đoạn) • <strong>${ds.total_queries || 0} câu hỏi giống hệt nhau</strong></span>
        </div>
        <div class="rag-same-corpus-right">
          <span>Gốc: <code>${escapeHtml(bc.actual_embed_backend || "hash")}</code></span>
          <span>vs</span>
          ${activeBadge}
        </div>
      `;
    }

    // 2. Headline 4 Visual KPI Cards with Dual Mini Bars (Accuracy + Recall + Output Tokens + Latency)
    const m = run.metrics || {};
    if (kpiGrid) {
      const kpiCardHtml = (cls, title, subtitle, metricKey, unit, fallbackNote, customFoot = "") => {
        const entry = m[metricKey] || {};
        if (!entry.applicable) {
          return `
            <article class="kpi-card ${cls}">
              <div class="kpi-top"><span class="kpi-label">${escapeHtml(title)}</span><span class="kpi-status-badge">N/A</span></div>
              <div class="kpi-big">N/A</div>
              <div class="kpi-meta">${escapeHtml(entry.reason || fallbackNote)}</div>
              <div class="kpi-foot">${escapeHtml(subtitle)}</div>
            </article>
          `;
        }
        const dObj = formatRagDelta(entry.delta, unit);
        const bVal = Number(entry.baseline || 0);
        const iVal = Number(entry.improved || 0);
        const isScale = unit === "ms" || unit === "tokens";
        const bW = isScale ? Math.min(100, (bVal / Math.max(bVal, iVal, 1)) * 100) : Math.min(100, bVal * 100);
        const iW = isScale ? Math.min(100, (iVal / Math.max(bVal, iVal, 1)) * 100) : Math.min(100, iVal * 100);
        return `
          <article class="kpi-card ${cls}">
            <div class="kpi-top">
              <span class="kpi-label">${escapeHtml(title)}</span>
              <span class="kpi-status-badge ${dObj.badgeCls}">${escapeHtml(dObj.text)}</span>
            </div>
            <div class="kpi-big ${dObj.bigCls}">${escapeHtml(formatRagMetricVal(entry.improved, unit))}</div>
            <div class="rag-kpi-bars">
              <div class="rag-kpi-bar-row">
                <span class="rag-kpi-bar-lbl">Bản gốc</span>
                <div class="rag-mini-track"><div class="rag-mini-fill base" style="width:${bW.toFixed(1)}%"></div></div>
                <span class="rag-kpi-bar-val">${escapeHtml(formatRagMetricVal(entry.baseline, unit))}</span>
              </div>
              <div class="rag-kpi-bar-row">
                <span class="rag-kpi-bar-lbl">Cải tiến</span>
                <div class="rag-mini-track"><div class="rag-mini-fill imp" style="width:${iW.toFixed(1)}%"></div></div>
                <span class="rag-kpi-bar-val">${escapeHtml(formatRagMetricVal(entry.improved, unit))}</span>
              </div>
            </div>
            <div class="kpi-foot">${escapeHtml(customFoot || `${subtitle} (${entry.labeled_count}/${entry.total_count} câu)`)}</div>
          </article>
        `;
      };
      const tokTot = m.output_tokens_total || {};
      const tokFoot = tokTot.applicable
        ? `Tổng đầu ra: ${formatRagMetricVal(tokTot.baseline, "tokens")} → ${formatRagMetricVal(tokTot.improved, "tokens")}`
        : "Đo bằng BPE Tokenizer nội bộ";
      kpiGrid.innerHTML =
        kpiCardHtml("kpi-struct", "Tỷ lệ chính xác (Pass Rate)", "Đúng tài liệu & đủ ý chính", "pass_rate", "pct", "Thiếu nhãn chuẩn") +
        kpiCardHtml("kpi-delta", "Tìm đúng tài liệu (Recall@5)", "Có tài liệu gốc trong Top 5", "recall_at_5", "pct", "Thiếu nhãn tài liệu") +
        kpiCardHtml("kpi-baseline", "Token đầu ra TB / câu", "Số token câu trả lời trung bình", "output_tokens_avg", "tokens", "Chưa có dữ liệu token", tokFoot) +
        kpiCardHtml("kpi-vram", "Tốc độ phản hồi (p50)", "Thời gian trả lời trung vị", "latency_p50_ms", "ms", "Không có dữ liệu");
    }

    // 2B. Render Dual Executive Visual SVG Charts (Accuracy % & Output Token Count)
    const renderGroupedSvgChart = (container, seriesItems, { maxVal, suffix = "%", digits = 1 }) => {
      if (!container) return;
      const valid = seriesItems.filter((it) => it.base != null && it.imp != null);
      if (valid.length === 0) {
        container.innerHTML = `<div class="rag-empty-hint">Chưa có nhãn hoặc dữ liệu để vẽ biểu đồ.</div>`;
        return;
      }
      const w = 480;
      const h = 232;
      const ml = 46;
      const mr = 14;
      const mt = 22;
      const mb = 44;
      const pw = w - ml - mr;
      const ph = h - mt - mb;
      const yMax = maxVal || Math.max(10, ...valid.flatMap((it) => [it.base, it.imp])) * 1.18;
      const slot = pw / valid.length;
      const bw = Math.min(28, slot * 0.28);
      const gap = 5;

      const gridLines = [0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
        const y = mt + ph - ph * frac;
        const lbl = (yMax * frac).toFixed(yMax >= 100 ? 0 : digits);
        return `
          <line x1="${ml}" y1="${y.toFixed(1)}" x2="${w - mr}" y2="${y.toFixed(1)}" stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3 3"/>
          <text x="${ml - 7}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="currentColor" fill-opacity="0.62">${lbl}</text>
        `;
      }).join("");

      const bars = valid.map((it, idx) => {
        const cx = ml + slot * (idx + 0.5);
        const bh1 = Math.max(2, (Math.max(0, it.base) / yMax) * ph);
        const bh2 = Math.max(2, (Math.max(0, it.imp) / yMax) * ph);
        const y1 = mt + ph - bh1;
        const y2 = mt + ph - bh2;
        const x1 = cx - bw - gap / 2;
        const x2 = cx + gap / 2;
        const fmt = (v) => (digits === 0 ? Math.round(v).toLocaleString("vi-VN") : v.toFixed(digits)) + suffix;
        return `
          <rect x="${x1.toFixed(1)}" y="${y1.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh1.toFixed(1)}" rx="4" fill="#94a3b8"/>
          <text x="${(x1 + bw / 2).toFixed(1)}" y="${(y1 - 5).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="currentColor" fill-opacity="0.72">${escapeHtml(fmt(it.base))}</text>
          <rect x="${x2.toFixed(1)}" y="${y2.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh2.toFixed(1)}" rx="4" fill="#10b981"/>
          <text x="${(x2 + bw / 2).toFixed(1)}" y="${(y2 - 5).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#10b981">${escapeHtml(fmt(it.imp))}</text>
          <text x="${cx.toFixed(1)}" y="${(mt + ph + 17).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="600" fill="currentColor" fill-opacity="0.85">${escapeHtml(it.label)}</text>
          ${it.sub ? `<text x="${cx.toFixed(1)}" y="${(mt + ph + 31).toFixed(1)}" text-anchor="middle" font-size="9.5" fill="currentColor" fill-opacity="0.58">${escapeHtml(it.sub)}</text>` : ""}
        `;
      }).join("");

      container.innerHTML = `
        <svg viewBox="0 0 ${w} ${h}" class="rag-inline-svg" role="img" aria-label="Biểu đồ so sánh">
          ${gridLines}
          <line x1="${ml}" y1="${mt + ph}" x2="${w - mr}" y2="${mt + ph}" stroke="currentColor" stroke-opacity="0.28"/>
          ${bars}
        </svg>
      `;
    };

    if (chartsSubtitle) {
      chartsSubtitle.textContent = `So sánh công bằng trên cùng ${(run.documents || []).length} tài liệu (${ds.total_queries || 0} câu hỏi) • Đo token đầu ra bằng BPE Tokenizer nội bộ.`;
    }
    const pctVal = (k) => (m[k]?.applicable ? Number(m[k].baseline) * 100 : null);
    const pctImp = (k) => (m[k]?.applicable ? Number(m[k].improved) * 100 : null);
    const accItems = [
      { label: "Pass Rate", sub: "Tỷ lệ đạt", base: pctVal("pass_rate"), imp: pctImp("pass_rate") },
      { label: "Recall@5", sub: "Đúng tài liệu", base: pctVal("recall_at_5"), imp: pctImp("recall_at_5") },
      { label: "Fact Rec", sub: "Đủ ý chính", base: pctVal("required_fact_recall"), imp: pctImp("required_fact_recall") },
      {
        label: "Sạch nguồn",
        sub: "100% − Trộn TL",
        base: m.cross_doc_contamination_rate?.applicable ? (1 - Number(m.cross_doc_contamination_rate.baseline)) * 100 : null,
        imp: m.cross_doc_contamination_rate?.applicable ? (1 - Number(m.cross_doc_contamination_rate.improved)) * 100 : null,
      },
      { label: "Chặn OOS", sub: "Refusal Rec", base: pctVal("refusal_recall"), imp: pctImp("refusal_recall") },
    ];
    renderGroupedSvgChart(chartAccuracyBox, accItems, { maxVal: 108, suffix: "%", digits: 1 });

    const tokAvgB = m.output_tokens_avg?.applicable ? Number(m.output_tokens_avg.baseline) : null;
    const tokAvgI = m.output_tokens_avg?.applicable ? Number(m.output_tokens_avg.improved) : null;
    const tokP50B = m.output_tokens_p50?.applicable ? Number(m.output_tokens_p50.baseline) : null;
    const tokP50I = m.output_tokens_p50?.applicable ? Number(m.output_tokens_p50.improved) : null;
    const tokTotB = m.output_tokens_total?.applicable ? Number(m.output_tokens_total.baseline) : null;
    const tokTotI = m.output_tokens_total?.applicable ? Number(m.output_tokens_total.improved) : null;
    const qCnt = Math.max(1, Number(ds.total_queries || m.output_tokens_avg?.total_count || 1));
    const tokScaleDiv = tokTotB != null && Math.max(tokTotB, tokTotI || 0) > Math.max(tokAvgB || 0, tokAvgI || 0) * 3 ? Math.max(10, Math.round(qCnt)) : 1;
    const tokItems = [
      { label: "TB / câu", sub: "Mean tokens", base: tokAvgB, imp: tokAvgI },
      { label: "Trung vị", sub: "p50 tokens", base: tokP50B, imp: tokP50I },
    ];
    if (chartTokensBox) {
      renderGroupedSvgChart(chartTokensBox, tokItems, { maxVal: null, suffix: "", digits: 1 });
      if (tokTotB != null && tokTotI != null) {
        const dTot = formatRagDelta(tokTotI - tokTotB, "tokens");
        const totStrip = document.createElement("div");
        totStrip.className = "rag-total-tokens-strip";
        totStrip.innerHTML = `
          <span><strong>Tổng Token đầu ra (${qCnt} câu):</strong></span>
          <span>Bản gốc: <strong>${Math.round(tokTotB).toLocaleString("vi-VN")} tok</strong></span>
          <span>→</span>
          <span>Cải tiến: <strong>${Math.round(tokTotI).toLocaleString("vi-VN")} tok</strong></span>
          <span class="rag-delta-pill ${dTot.cls}">${escapeHtml(dTot.text)}</span>
        `;
        chartTokensBox.appendChild(totStrip);
      }
    }

    // 3. Full 12-row Visual Bar Table (Bảng 1 — Selected / Device Dataset)
    if (passCriteriaNote) {
      passCriteriaNote.textContent = run.pass_criteria ? `Quy tắc chấm Đạt: ${run.pass_criteria}` : "";
    }
    if (deviceResultFileBadge) {
      const rf = run.result_file || (run.run_id ? `webapp/data/rag_eval/runs/${run.run_id}.json` : "—");
      deviceResultFileBadge.textContent = `File: ${rf}`;
    }
    if (metricsTableBody) {
      metricsTableBody.innerHTML = buildVisualMetricRows(m, ds.total_queries || 0);
    }

    // 4. Bucket Breakdown Table
    if (bucketTableWrap) {
      const buckets = run.by_bucket || [];
      if (buckets.length === 0) {
        bucketTableWrap.innerHTML = `<div class="rag-empty-hint">Dataset không có trường <code>bucket</code> hoặc chưa có nhãn chấm Pass Rate.</div>`;
      } else {
        const bRows = buckets
          .map((b) => {
            const diff =
              b.baseline_pass_rate != null && b.improved_pass_rate != null
                ? b.improved_pass_rate - b.baseline_pass_rate
                : null;
            const dObj = formatRagDelta(diff, "pct");
            return `
              <tr>
                <td>${escapeHtml(b.bucket)}</td>
                <td>${b.n}</td>
                <td>${escapeHtml(formatRagMetricVal(b.baseline_pass_rate, "pct"))}</td>
                <td><strong>${escapeHtml(formatRagMetricVal(b.improved_pass_rate, "pct"))}</strong></td>
                <td class="${dObj.cls}">${escapeHtml(dObj.text)}</td>
              </tr>
            `;
          })
          .join("");
        bucketTableWrap.innerHTML = `
          <table class="bench-table">
            <thead><tr><th>Nhóm (Bucket)</th><th>Số câu</th><th>Bản gốc</th><th>Bản cải tiến</th><th>Δ</th></tr></thead>
            <tbody>${bRows}</tbody>
          </table>
        `;
      }
    }

    // 5. Refusal Confusion Matrix + Error Breakdown
    if (refusalErrorBox) {
      const rb = run.refusal_counts?.baseline || {};
      const ri = run.refusal_counts?.improved || {};
      const eb = run.error_counts?.baseline || {};
      const ei = run.error_counts?.improved || {};
      const allErrKeys = [...new Set([...Object.keys(eb), ...Object.keys(ei)])].sort();

      const refusalHtml =
        (rb.labeled || 0) > 0
          ? `
            <div class="ablation-item">
              <div class="ablation-top">
                <span class="ablation-name">Ma trận Từ chối (should_refuse • ${rb.labeled} câu có nhãn)</span>
                <span class="kpi-status-badge ok">TP / FP / FN / TN</span>
              </div>
              <div class="eval-mini-grid">
                <div class="eval-mini-cell">
                  <div class="eval-mini-lbl">Bản gốc (Baseline)</div>
                  <div class="eval-mini-val">TP=${rb.tp ?? 0} • FP=${rb.fp ?? 0} • FN=${rb.fn ?? 0} • TN=${rb.tn ?? 0}</div>
                </div>
                <div class="eval-mini-cell">
                  <div class="eval-mini-lbl">Bản cải tiến (Improved)</div>
                  <div class="eval-mini-val">TP=${ri.tp ?? 0} • FP=${ri.fp ?? 0} • FN=${ri.fn ?? 0} • TN=${ri.tn ?? 0}</div>
                </div>
              </div>
            </div>
          `
          : `
            <div class="ablation-item">
              <div class="ablation-top"><span class="ablation-name">Ma trận Từ chối</span><span class="kpi-status-badge">N/A</span></div>
              <div class="ablation-desc">Dataset không có nhãn <code>should_refuse</code>.</div>
            </div>
          `;

      const errHtml =
        allErrKeys.length > 0
          ? `
            <div class="ablation-item">
              <div class="ablation-top"><span class="ablation-name">Phân loại lỗi (Bản gốc → Bản cải tiến)</span></div>
              <div class="eval-mini-grid">
                ${allErrKeys
                  .map((k) => {
                    const diff = (ei[k] || 0) - (eb[k] || 0);
                    const cls = diff > 0 ? "delta-pos" : diff < 0 ? "delta-neg" : "delta-flat";
                    const diffTag = diff > 0 ? ` (▲ +${diff})` : diff < 0 ? ` (▼ ${diff})` : " (0)";
                    return `
                  <div class="eval-mini-cell">
                    <div class="eval-mini-lbl">${escapeHtml(RAG_ERROR_LABELS[k] || k)}</div>
                    <div class="eval-mini-val ${cls}">${eb[k] || 0} → ${ei[k] || 0}${diffTag}</div>
                  </div>`;
                  })
                  .join("")}
              </div>
            </div>
          `
          : `
            <div class="ablation-item">
              <div class="ablation-top"><span class="ablation-name">Phân loại lỗi</span><span class="kpi-status-badge ok">0 lỗi</span></div>
              <div class="ablation-desc">Không ghi nhận lỗi nào trên các câu có nhãn chuẩn.</div>
            </div>
          `;

      refusalErrorBox.innerHTML = refusalHtml + errHtml;
    }

    // 6. Per-item comparison table
    renderRunItems(run);
    renderSavedRuns();
  }

  function renderAllDatasetsSuite(suite) {
    if (!allSuiteEmpty || !allSuiteContent) return;
    if (!suite || !suite.aggregate_metrics) {
      allSuiteEmpty.classList.remove("hidden");
      allSuiteContent.classList.add("hidden");
      if (allSuiteConfigStrip) allSuiteConfigStrip.classList.add("hidden");
      if (allSuiteMeta) {
        allSuiteMeta.textContent = "Chưa có file kết quả được ghi nhận trên đĩa. Nhấn nút chạy để đo thực tế (0% dữ liệu ảo).";
      }
      return;
    }

    allSuiteEmpty.classList.add("hidden");
    allSuiteContent.classList.remove("hidden");
    const when = suite.created_at ? new Date(suite.created_at).toLocaleString("vi-VN") : "";
    if (allSuiteFileBadge) {
      allSuiteFileBadge.textContent = `Nguồn file: ${suite.result_file || "results/rag_all_datasets_comparison.json"}`;
    }
    if (allSuiteMeta) {
      allSuiteMeta.textContent =
        `${suite.dataset_count || 0} tập dataset • Đã đo thực tế ${suite.total_evaluated_queries || 0} / ${suite.total_source_rows || 0} câu • ` +
        `${suite.total_documents || 0} tài liệu • Profile: ${suite.profile?.short_name || suite.profile?.id || "—"} • Ghi lúc ${when} (${suite.duration_sec ?? 0}s)`;
    }

    if (allSuiteConfigStrip && suite.configs) {
      const bc = suite.configs.baseline || {};
      const ic = suite.configs.improved || {};
      const fbParts = [];
      if (ic.embed_fallback_reason) fbParts.push(`Embed fallback: ${ic.embed_fallback_reason}`);
      if (ic.heads_fallback_reason) fbParts.push(`5 Heads: ${ic.heads_fallback_reason}`);
      const headSummary = `H1=${ic.use_head1_active ? "ON" : "OFF"}, H2=${ic.use_head2_active ? "ON" : "OFF"}, H3=${ic.use_head3_active ? "ON" : "OFF"}, H4=${ic.use_head4_active ? "ON" : "OFF"}, H5=${ic.use_head5_active ? "ON" : "OFF"}, H6=${ic.use_head6_active ? "ON" : "OFF"}`;
      allSuiteConfigStrip.classList.remove("hidden");
      allSuiteConfigStrip.innerHTML =
        `<strong>Bản gốc:</strong> <code>${escapeHtml(bc.actual_embed_backend || "hash")}</code> + ${escapeHtml(bc.retrieval_engine || "legacy")} ` +
        `&nbsp;|&nbsp; <strong>Bản cải tiến (v3.0):</strong> <code>${escapeHtml(ic.actual_embed_backend || "hash")}</code> + ${escapeHtml(ic.retrieval_engine || "hybrid")} ` +
        `(${headSummary})` +
        (fbParts.length ? `<div class="rag-na-reason" style="color:#f59e0b;margin-top:4px;">${escapeHtml(fbParts.join(" • "))}</div>` : "");
    }

    // 2A: Pooled Micro-Average Visual Dual-Bar Table
    const aggM = suite.aggregate_metrics || {};
    if (allMetricsTableBody) {
      allMetricsTableBody.innerHTML = buildVisualMetricRows(aggM, suite.total_evaluated_queries || 0);
    }

    // 2B: Per-Dataset Breakdown Table (with visual pass rate mini bars & green/red pills)
    if (allPerDatasetBody) {
      const dsList = suite.per_dataset || [];
      if (dsList.length === 0) {
        allPerDatasetBody.innerHTML = `<tr><td colspan="9" class="bench-empty-cell">Không có tập dataset nào trong file kết quả.</td></tr>`;
      } else {
        allPerDatasetBody.innerHTML = dsList
          .map((d) => {
            const dm = d.metrics || {};
            const pEntry = dm.pass_rate || {};
            const pDelta = formatRagDelta(pEntry.delta, "pct");
            const r5 = dm.recall_at_5 || {};
            const cont = dm.cross_doc_contamination_rate || {};
            const fact = dm.required_fact_recall || {};
            const tokAvg = dm.output_tokens_avg || {};
            const tokTot = dm.output_tokens_total || {};
            const lat = dm.latency_p50_ms || {};
            const fmtPair = (e, u) =>
              e.applicable
                ? `${formatRagMetricVal(e.baseline, u)} → <strong>${formatRagMetricVal(e.improved, u)}</strong>`
                : `<span class="rag-na-tag">N/A</span>`;
            const tokCell = tokAvg.applicable
              ? `<div>${fmtPair(tokAvg, "tokens")}</div>${tokTot.applicable ? `<div class="rag-cell-sub">Tổng: ${formatRagMetricVal(tokTot.baseline, "tokens")} → ${formatRagMetricVal(tokTot.improved, "tokens")}</div>` : ""}`
              : `<span class="rag-na-tag">N/A</span>`;
            let bp = pEntry.applicable ? Math.min(100, Number(pEntry.baseline || 0) * 100) : 0;
            let ip = pEntry.applicable ? Math.min(100, Number(pEntry.improved || 0) * 100) : 0;
            if (pEntry.applicable && bp === 0 && ip === 0) {
              bp = 8;
              ip = 8;
            }
            const passBarHtml = pEntry.applicable
              ? `
                <div class="rag-bar-compare" style="min-width:170px;">
                  <div class="rag-bar-line" style="grid-template-columns:46px 1fr 54px;">
                    <span class="rag-bar-tag">Gốc</span>
                    <div class="rag-mini-track"><div class="rag-mini-fill base" style="width:${bp.toFixed(1)}%"></div></div>
                    <span class="rag-bar-num">${escapeHtml(formatRagMetricVal(pEntry.baseline, "pct"))}</span>
                  </div>
                  <div class="rag-bar-line" style="grid-template-columns:46px 1fr 54px;">
                    <span class="rag-bar-tag">Cải tiến</span>
                    <div class="rag-mini-track"><div class="rag-mini-fill imp" style="width:${ip.toFixed(1)}%"></div></div>
                    <span class="rag-bar-num">${escapeHtml(formatRagMetricVal(pEntry.improved, "pct"))}</span>
                  </div>
                </div>
              `
              : `<span class="rag-na-tag">N/A</span>`;
            return `
              <tr>
                <td>
                  <div><strong>${escapeHtml(d.name)}</strong></div>
                  <div class="rag-cell-sub"><code>${escapeHtml(d.source_file)}</code> • ${d.doc_count} TL</div>
                </td>
                <td>${d.evaluated_queries} / ${d.source_total_rows}</td>
                <td>${passBarHtml}</td>
                <td><span class="rag-delta-pill ${pDelta.cls}">${escapeHtml(pDelta.text)}</span></td>
                <td>${fmtPair(r5, "pct")}</td>
                <td>${fmtPair(cont, "pct")}</td>
                <td>${fmtPair(fact, "pct")}</td>
                <td>${tokCell}</td>
                <td>${fmtPair(lat, "ms")}</td>
              </tr>
            `;
          })
          .join("");
      }
    }
  }

  async function executeAllDatasetsSuite() {
    if (ragEvalState.isRunning) return;
    ragEvalState.isRunning = true;
    if (runAllSuiteBtn) runAllSuiteBtn.disabled = true;
    if (runEvalBtn) runEvalBtn.disabled = true;
    if (allSuiteStatus) {
      allSuiteStatus.classList.remove("hidden");
      allSuiteStatus.textContent = "Đang chạy đối chiếu thật trên TẤT CẢ các tập dataset trong code và ghi ra results/rag_all_datasets_comparison.json...";
    }
    try {
      const res = await fetch("/api/rag-eval/suite/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profile_id: profileSelect ? profileSelect.value : "full_architecture",
          max_per_large_dataset: suiteSampleSelect ? Number(suiteSampleSelect.value) : 60,
          top_k: topKSelect ? Number(topKSelect.value) || 5 : 5,
          seed: 42,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      renderAllDatasetsSuite(data.suite);
      if (allSuiteStatus) {
        allSuiteStatus.textContent = `Đã đo xong ${data.suite.total_evaluated_queries} câu trên ${data.suite.dataset_count} tập dataset trong ${data.suite.duration_sec}s và ghi vào ${data.suite.result_file}.`;
      }
      showToast("Đã chạy xong và ghi nhận kết quả tổng hợp tất cả dataset!");
    } catch (err) {
      if (allSuiteStatus) {
        allSuiteStatus.classList.remove("hidden");
        allSuiteStatus.textContent = `Lỗi chạy tổng hợp: ${err.message}`;
      }
      showToast(err.message || "Lỗi chạy tổng hợp tất cả dataset.");
    } finally {
      ragEvalState.isRunning = false;
      if (runAllSuiteBtn) runAllSuiteBtn.disabled = false;
      if (runEvalBtn) runEvalBtn.disabled = false;
    }
  }

  if (runAllSuiteBtn) runAllSuiteBtn.addEventListener("click", executeAllDatasetsSuite);

  if (quickDeviceFileBtn && quickDeviceFileInput) {
    quickDeviceFileBtn.addEventListener("click", () => quickDeviceFileInput.click());
    quickDeviceFileInput.addEventListener("change", async () => {
      const f = quickDeviceFileInput.files && quickDeviceFileInput.files[0];
      if (!f) return;
      try {
        const fd = new FormData();
        fd.append("file", f);
        fd.append("name", f.name.replace(/\.(jsonl|json|ndjson|txt)$/i, ""));
        fd.append("default_doc_scope", docScopeSelect ? docScopeSelect.value : "active_kb");
        const res = await fetch("/api/rag-eval/datasets/upload", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Không thể nạp tệp dataset từ thiết bị.");
        await refreshRagEvalMeta(false);
        if (data.dataset && data.dataset.dataset_id) {
          datasetSelect.value = data.dataset.dataset_id;
          renderDatasetSummary();
          renderDocChecklist();
        }
        showToast(`Đã nạp dataset từ thiết bị: ${f.name} (${data.dataset.total_queries} câu). Nhấn 'Chạy đối chiếu' để đo.`);
      } catch (err) {
        showToast(err.message || "Lỗi đọc tệp dataset từ thiết bị.");
      } finally {
        quickDeviceFileInput.value = "";
      }
    });
  }

  async function loadSavedRun(runId) {
    try {
      const res = await fetch(`/api/rag-eval/runs/${encodeURIComponent(runId)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.run) renderRunReport(data.run);
    } catch (err) {
      showToast(`Không tải được phiên đối chiếu: ${err.message}`);
    }
  }

  async function refreshRagEvalMeta(keepSelectedId = true) {
    try {
      const prevDsId = keepSelectedId ? datasetSelect.value : null;
      const prevProfId = profileSelect.value;
      const res = await fetch("/api/rag-eval/meta");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      ragEvalState.profiles = data.profiles || [];
      ragEvalState.formatGuide = data.format_guide || null;
      ragEvalState.datasets = data.datasets || [];
      ragEvalState.runs = data.runs || [];

      datasetSelect.innerHTML = ragEvalState.datasets
        .map(
          (d) =>
            `<option value="${escapeHtml(d.dataset_id)}">${escapeHtml(d.name)} (${d.total_queries} câu${d.source === "custom" ? " • thủ công" : ""})</option>`
        )
        .join("");
      if (prevDsId && ragEvalState.datasets.some((d) => d.dataset_id === prevDsId)) {
        datasetSelect.value = prevDsId;
      }

      profileSelect.innerHTML = ragEvalState.profiles
        .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)}</option>`)
        .join("");
      if (prevProfId && ragEvalState.profiles.some((p) => p.id === prevProfId)) {
        profileSelect.value = prevProfId;
      }

      const curDs = ragEvalState.datasets.find((d) => d.dataset_id === datasetSelect.value);
      if (curDs && !prevDsId && curDs.default_doc_scope && docScopeSelect) {
        docScopeSelect.value = curDs.default_doc_scope;
      }

      renderDatasetSummary();
      renderProfileDesc();
      renderDocChecklist();
      renderFormatGuide();
      renderSavedRuns();
      renderAllDatasetsSuite(data.all_datasets_suite || null);

      if (!ragEvalState.activeRun && ragEvalState.runs.length > 0) {
        loadSavedRun(ragEvalState.runs[0].run_id);
      }
      if (statusPill) {
        statusPill.textContent = `${ragEvalState.datasets.length} dataset • ${ragEvalState.runs.length} phiên đã lưu`;
      }
    } catch (err) {
      if (statusPill) statusPill.textContent = `Lỗi tải RAG Eval: ${err.message}`;
    }
  }

  window._refreshRagEvalMeta = () => refreshRagEvalMeta(true);

  datasetSelect.addEventListener("change", () => {
    const curDs = ragEvalState.datasets.find((d) => d.dataset_id === datasetSelect.value);
    if (curDs && curDs.default_doc_scope && docScopeSelect) {
      docScopeSelect.value = curDs.default_doc_scope;
    }
    renderDatasetSummary();
    renderDocChecklist();
  });

  if (profileSelect) profileSelect.addEventListener("change", renderProfileDesc);

  if (deleteDatasetBtn) {
    deleteDatasetBtn.addEventListener("click", async () => {
      const dsId = datasetSelect.value;
      if (!dsId) return;
      try {
        const res = await fetch(`/api/rag-eval/datasets/${encodeURIComponent(dsId)}`, { method: "DELETE" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Không thể xóa dataset.");
        showToast("Đã xóa dataset tùy chỉnh.");
        await refreshRagEvalMeta(false);
      } catch (err) {
        showToast(err.message);
      }
    });
  }

  if (toggleAddDatasetBtn && addDatasetCard) {
    toggleAddDatasetBtn.addEventListener("click", () => {
      addDatasetCard.classList.toggle("hidden");
      showAddError("");
    });
  }
  if (closeAddDatasetBtn && addDatasetCard) {
    closeAddDatasetBtn.addEventListener("click", () => addDatasetCard.classList.add("hidden"));
  }
  if (scrollGuideBtn && formatGuideCard) {
    scrollGuideBtn.addEventListener("click", () => {
      formatGuideCard.open = true;
      const reducedMotion = typeof window !== "undefined" && window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      formatGuideCard.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
    });
  }
  if (refreshMetaBtn) {
    refreshMetaBtn.addEventListener("click", () => {
      refreshRagEvalMeta(true);
      showToast("Đã làm mới danh sách dataset & lịch sử đối chiếu.");
    });
  }

  if (fillSampleJsonBtn && newDsText) {
    fillSampleJsonBtn.addEventListener("click", () => {
      if (ragEvalState.formatGuide?.sample_json) {
        newDsText.value = ragEvalState.formatGuide.sample_json;
        if (newDsName && !newDsName.value.trim()) newDsName.value = "Bộ test mẫu JSON";
        showAddError("");
      }
    });
  }
  if (fillSampleJsonlBtn && newDsText) {
    fillSampleJsonlBtn.addEventListener("click", () => {
      if (ragEvalState.formatGuide?.sample_jsonl) {
        newDsText.value = ragEvalState.formatGuide.sample_jsonl;
        if (newDsName && !newDsName.value.trim()) newDsName.value = "Bộ test mẫu JSONL";
        showAddError("");
      }
    });
  }

  if (uploadDatasetFileBtn && datasetFileInput) {
    uploadDatasetFileBtn.addEventListener("click", () => datasetFileInput.click());
    datasetFileInput.addEventListener("change", async () => {
      const f = datasetFileInput.files && datasetFileInput.files[0];
      if (!f) return;
      try {
        const txt = await f.text();
        if (newDsText) newDsText.value = txt;
        if (newDsName && !newDsName.value.trim()) {
          newDsName.value = f.name.replace(/\.(jsonl|json|ndjson|txt)$/i, "");
        }
        showAddError("");
        showToast(`Đã đọc tệp ${f.name} (${txt.length} ký tự). Nhấn Lưu Dataset để lưu lại.`);
      } catch (err) {
        showAddError(`Không đọc được tệp: ${err.message}`);
      } finally {
        datasetFileInput.value = "";
      }
    });
  }

  async function saveManualDataset(andRun = false) {
    const rawText = (newDsText ? newDsText.value : "").trim();
    if (!rawText) {
      showAddError("Vui lòng dán nội dung JSON/JSONL hoặc tải lên tệp trước khi lưu.");
      return;
    }
    showAddError("");
    if (saveDatasetBtn) saveDatasetBtn.disabled = true;
    if (saveAndRunBtn) saveAndRunBtn.disabled = true;
    try {
      const res = await fetch("/api/rag-eval/datasets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: newDsName ? newDsName.value.trim() : "",
          description: newDsDesc ? newDsDesc.value.trim() : "",
          default_doc_scope: newDsScope ? newDsScope.value : "active_kb",
          raw_text: rawText,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không thể lưu dataset.");
      const saved = data.dataset;
      await refreshRagEvalMeta(false);
      if (saved && saved.dataset_id) {
        datasetSelect.value = saved.dataset_id;
        if (saved.default_doc_scope && docScopeSelect) {
          docScopeSelect.value = saved.default_doc_scope;
        }
        renderDatasetSummary();
        renderDocChecklist();
      }
      if (addDatasetCard) addDatasetCard.classList.add("hidden");
      if (newDsName) newDsName.value = "";
      if (newDsDesc) newDsDesc.value = "";
      if (newDsText) newDsText.value = "";
      showToast(`Đã lưu dataset "${saved.name}" (${saved.total_queries} câu).`);
      if (andRun) {
        await executeRagComparison();
      }
    } catch (err) {
      showAddError(err.message || "Lỗi lưu dataset.");
    } finally {
      if (saveDatasetBtn) saveDatasetBtn.disabled = false;
      if (saveAndRunBtn) saveAndRunBtn.disabled = false;
    }
  }

  if (saveDatasetBtn) saveDatasetBtn.addEventListener("click", () => saveManualDataset(false));
  if (saveAndRunBtn) saveAndRunBtn.addEventListener("click", () => saveManualDataset(true));

  async function executeRagComparison() {
    if (ragEvalState.isRunning) return;
    const dsId = datasetSelect.value;
    if (!dsId) {
      showToast("Vui lòng chọn hoặc thêm một dataset trước.");
      return;
    }
    const scope = docScopeSelect ? docScopeSelect.value : "active_kb";
    let selDocs = null;
    if (scope === "active_kb") {
      selDocs = ragEvalState.selectedDocIds ? [...ragEvalState.selectedDocIds] : [];
      if (selDocs.length === 0) {
        showToast("Vui lòng tick chọn ít nhất 1 tài liệu trong Kho tài liệu hoặc đổi sang Corpus mẫu.");
        return;
      }
    }

    ragEvalState.isRunning = true;
    if (runEvalBtn) runEvalBtn.disabled = true;
    if (runStatus) runStatus.textContent = "Đang chạy đối chiếu Bản gốc và Bản cải tiến trên cùng bộ câu hỏi & tài liệu...";
    if (statusPill) statusPill.textContent = "ĐANG CHẠY ĐỐI CHIẾU RAG...";

    try {
      const res = await fetch("/api/rag-eval/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: dsId,
          profile_id: profileSelect ? profileSelect.value : "full_architecture",
          doc_scope: scope,
          selected_doc_ids: selDocs,
          top_k: topKSelect ? Number(topKSelect.value) || 5 : 5,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      ragEvalState.runs = data.runs || ragEvalState.runs;
      renderRunReport(data.run);
      if (runStatus) runStatus.textContent = `Hoàn tất trong ${data.run.duration_sec}s • Đã lưu phiên ${data.run.run_id}`;
      if (statusPill) statusPill.textContent = `Hoàn tất • ${ragEvalState.runs.length} phiên đã lưu`;
      showToast("Đã hoàn tất đối chiếu và lưu kết quả!");
    } catch (err) {
      if (runStatus) runStatus.textContent = `Lỗi: ${err.message}`;
      if (statusPill) statusPill.textContent = "Lỗi chạy đối chiếu";
      showToast(err.message || "Không thể chạy đối chiếu.");
    } finally {
      ragEvalState.isRunning = false;
      if (runEvalBtn) runEvalBtn.disabled = false;
    }
  }

  if (runEvalBtn) runEvalBtn.addEventListener("click", executeRagComparison);

  if (itemFilterBar) {
    itemFilterBar.querySelectorAll("[data-item-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        ragEvalState.itemFilter = btn.getAttribute("data-item-filter") || "all";
        itemFilterBar.querySelectorAll("[data-item-filter]").forEach((b) => b.classList.toggle("active", b === btn));
        if (ragEvalState.activeRun) renderRunItems(ragEvalState.activeRun);
      });
    });
  }

  const copyText = async (txt, label) => {
    if (!txt) return;
    try {
      await navigator.clipboard.writeText(txt);
      showToast(`Đã sao chép ${label}.`);
    } catch {
      showToast("Không sao chép được tự động, hãy chọn và copy thủ công.");
    }
  };
  const downloadText = (txt, filename, mime) => {
    if (!txt) return;
    const blob = new Blob([txt], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  if (copySampleJsonBtn) copySampleJsonBtn.addEventListener("click", () => copyText(ragEvalState.formatGuide?.sample_json, "mẫu JSON"));
  if (copySampleJsonlBtn) copySampleJsonlBtn.addEventListener("click", () => copyText(ragEvalState.formatGuide?.sample_jsonl, "mẫu JSONL"));
  if (downloadSampleJsonBtn) downloadSampleJsonBtn.addEventListener("click", () => downloadText(ragEvalState.formatGuide?.sample_json, "sample_rag_dataset.json", "application/json;charset=utf-8"));
  if (downloadSampleJsonlBtn) downloadSampleJsonlBtn.addEventListener("click", () => downloadText(ragEvalState.formatGuide?.sample_jsonl, "sample_rag_dataset.jsonl", "application/x-ndjson;charset=utf-8"));

  refreshRagEvalMeta(false);
}

// ==========================================================================
// Boot
// ==========================================================================
initTheme();
initAuthUI();
syncModeSwitcherUI();
initNetworkMonitor();
loadSessions();
fetchHealthAndDocs();
fetchSnapshots();
fetchBenchmarkCompare();
setupBenchmarkAutoRefresh();
initRagEvalDashboard();
window._hopeStudioHooks = {
  getState: () => state,
  getActiveSession,
  sendPrompt,
  fetchHealthAndDocs,
  showToast,
  renderDocuments,
  renderInlineMarkdown,
  openCitationModal,
  onNotebookSwitched: (nbId) => {
    const scoped = state.sessions.filter((s) => (s.notebookId || "default") === (nbId || "default"));
    state.activeSessionId = scoped.length ? scoped[0].id : null;
    renderHistory();
    renderActiveSession();
  },
};

setActiveView('chat');
