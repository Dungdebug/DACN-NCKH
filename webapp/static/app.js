/* ==========================================================================
   HOPE DocChat — Gemini / ChatGPT Style Interactive Client
   ========================================================================== */

const STORAGE_SESSIONS_KEY = "hope_docchat_sessions_v1";
const STORAGE_THEME_KEY = "hope_docchat_theme_v1";
const STORAGE_MODE_KEY = "hope_docchat_mode_v1";

const state = {
  sessions: [],
  activeSessionId: null,
  documents: [],
  hasHiddenBuiltins: false,
  modes: [],
  activeMode: localStorage.getItem(STORAGE_MODE_KEY) || "cms_rag",
  isStreaming: false,
  abortController: null,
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
  modalDocName.textContent = `[${cit.index}] ${cit.doc_name}`;
  modalSection.textContent = `${cit.section} • Độ khớp ${cit.relevance_pct}%`;
  modalContent.textContent = cit.text;
  citationModal.classList.remove("hidden");
}

closeModalBtn.addEventListener("click", () => citationModal.classList.add("hidden"));
citationModal.addEventListener("click", (e) => {
  if (e.target === citationModal) citationModal.classList.add("hidden");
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
      modelDropdown.classList.add("hidden");
      showToast(`Đã chuyển chế độ sang ${m.name}`);
    });
    modelDropdown.appendChild(btn);
  });
}

modelPickerBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  modelDropdown.classList.toggle("hidden");
});

document.addEventListener("click", () => modelDropdown.classList.add("hidden"));

// ==========================================================================
// Chat Sessions (Persisted in localStorage)
// ==========================================================================
function loadSessions() {
  try {
    const raw = localStorage.getItem(STORAGE_SESSIONS_KEY);
    state.sessions = raw ? JSON.parse(raw) : [];
  } catch {
    state.sessions = [];
  }
  if (state.sessions.length > 0) {
    state.activeSessionId = state.sessions[0].id;
  }
  renderHistory();
  renderActiveSession();
}

function saveSessions() {
  localStorage.setItem(STORAGE_SESSIONS_KEY, JSON.stringify(state.sessions.slice(0, 40)));
}

function getActiveSession() {
  return state.sessions.find((s) => s.id === state.activeSessionId) || null;
}

function createNewSession(initialTitle = "Cuộc trò chuyện mới") {
  const sess = {
    id: "chat_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6),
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
  if (state.sessions.length === 0) {
    const empty = document.createElement("div");
    empty.style.cssText = "font-size:12px;color:var(--text-muted);padding:6px;";
    empty.textContent = "Chưa có lịch sử trò chuyện";
    chatHistoryList.appendChild(empty);
    return;
  }

  state.sessions.forEach((sess) => {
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
        state.activeSessionId = state.sessions[0]?.id || null;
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

    renderModelDropdown();
    renderDocuments();
  } catch (err) {
    hwStatusText.textContent = "Mất kết nối server";
  }
}

function renderDocuments() {
  docList.innerHTML = "";
  const enabledCount = state.documents.filter((d) => d.enabled).length;
  docCountBadge.textContent = `${enabledCount}/${state.documents.length}`;
  composerScopeInfo.textContent = `Đang tra cứu trên ${enabledCount} tài liệu • Nhấn Enter để gửi, Shift+Enter xuống dòng`;

  clearAllDocsBtn.classList.toggle("hidden", state.documents.length === 0);
  restoreDocsBtn.classList.toggle("hidden", !state.hasHiddenBuiltins);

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
      renderDocuments();
      await fetch(`/api/documents/${encodeURIComponent(doc.doc_id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: cb.checked }),
      });
    });

    const meta = document.createElement("div");
    meta.className = "doc-meta";
    meta.innerHTML = `
      <div class="doc-name" title="${escapeHtml(doc.name)}">${escapeHtml(doc.name)}</div>
      <div class="doc-sub">${doc.num_chunks} đoạn • ${doc.category === "uploaded" ? "Tải lên" : "Sẵn có"}</div>
    `;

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

    item.appendChild(cb);
    item.appendChild(meta);
    item.appendChild(del);
    docList.appendChild(item);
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

async function handleUploadFiles(files) {
  if (!files || files.length === 0) return;
  for (const file of files) {
    const fd = new FormData();
    fd.append("file", file);
    showToast(`Đang nạp tài liệu "${file.name}"...`);
    try {
      const res = await fetch("/api/documents/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        showToast(`Lỗi: ${data.detail || "Không thể tải lên"}`);
      } else {
        showToast(`Đã nạp "${data.document.name}" (${data.document.num_chunks} đoạn)`);
        await fetchHealthAndDocs();
      }
    } catch {
      showToast(`Lỗi mạng khi tải "${file.name}"`);
    }
  }
}

attachBtn.addEventListener("click", () => fileInput.click());
sidebarUploadBtn.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  handleUploadFiles(fileInput.files);
  fileInput.value = "";
});

// Drag & Drop across entire window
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
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropOverlay.classList.add("hidden");
  if (e.dataTransfer?.files?.length) {
    handleUploadFiles(e.dataTransfer.files);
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

function renderInlineMarkdown(text) {
  let s = escapeHtml(text);
  // Inline code
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Bold + italic
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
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

    // Headings
    const hMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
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
  avatar.innerHTML = "<span>✦</span>";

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

  // Citations chips
  if (msg.citations && msg.citations.length > 0) {
    const bar = document.createElement("div");
    bar.className = "citations-bar";
    msg.citations.forEach((cit) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "citation-chip";
      chip.innerHTML = `
        <span class="cit-num">[${cit.index}]</span>
        <span class="cit-label">${escapeHtml(cit.section)}</span>
      `;
      chip.title = `${cit.doc_name} — ${cit.section} (${cit.relevance_pct}%)`;
      chip.addEventListener("click", () => openCitationModal(cit));
      bar.appendChild(chip);
    });
    body.appendChild(bar);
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

async function sendPrompt(text) {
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
  await streamAnswer(query, sess);
}

async function streamAnswer(query, sess) {
  const assistantMsg = {
    role: "assistant",
    content: "",
    citations: [],
    telemetry: null,
    loading: true,
  };
  sess.messages.push(assistantMsg);
  renderActiveSession();

  setStreamingUI(true);
  state.abortController = new AbortController();

  const activeDocIds = state.documents.filter((d) => d.enabled).map((d) => d.doc_id);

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
    const liveMd = msgNodes[msgNodes.length - 1]?.querySelector(".md-content");

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const events = buffer.split("\n\n");
      buffer = events.pop() || "";

      for (const evt of events) {
        if (!evt.startsWith("data: ")) continue;
        const payload = JSON.parse(evt.slice(6));
        if (payload.type === "meta") {
          assistantMsg.citations = payload.citations || [];
          assistantMsg.telemetry = payload.telemetry || null;
          assistantMsg.loading = false;
        } else if (payload.type === "delta") {
          assistantMsg.loading = false;
          assistantMsg.content += payload.content;
          if (liveMd) {
            liveMd.innerHTML = renderMarkdown(assistantMsg.content);
            scrollToBottom();
          }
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
    saveSessions();
    renderActiveSession();
  }
}

// ==========================================================================
// Composer & Suggestion Events
// ==========================================================================
function autoResizeTextarea() {
  promptInput.style.height = "auto";
  promptInput.style.height = Math.min(promptInput.scrollHeight, 170) + "px";
  if (!state.isStreaming) {
    sendBtn.disabled = !promptInput.value.trim();
  }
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

// ==========================================================================
// Boot
// ==========================================================================
initTheme();
loadSessions();
fetchHealthAndDocs();
