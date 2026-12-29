/* ==========================================================================
   Struct-HOPE Interactive Mind Map Canvas (NotebookLM-Style Pure Offline SVG)
   Zero external CDN / Zero Mermaid.js dependency — 100% Homegrown SVG Engine:
   - Left-to-right curved cubic Bezier branching tree (Root -> Chapters -> Concepts)
   - Interactive Expand / Collapse (+/- with child counter badges)
   - Smooth Drag-to-Pan, Wheel & Button Zoom, Auto-Fit, Fullscreen Lightbox
   - Click any node -> Ask grounded question scoped to that source document
   - Toggleable Head 1 Semantic Cross-Links + Standalone SVG Export (.svg)
   ========================================================================== */

(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const BRANCH_PALETTE = [
    { stroke: "#60a5fa", fillDark: "rgba(59,130,246,0.16)", fillLight: "#eff6ff", borderDark: "rgba(96,165,250,0.48)", borderLight: "#93c5fd", textDark: "#dbeafe", textLight: "#1e3a8a" },
    { stroke: "#a78bfa", fillDark: "rgba(139,92,246,0.16)", fillLight: "#f5f3ff", borderDark: "rgba(167,139,250,0.48)", borderLight: "#c4b5fd", textDark: "#ede9fe", textLight: "#4c1d95" },
    { stroke: "#2dd4bf", fillDark: "rgba(20,184,166,0.16)", fillLight: "#f0fdfa", borderDark: "rgba(45,212,191,0.48)", borderLight: "#5eead4", textDark: "#ccfbf1", textLight: "#134e4a" },
    { stroke: "#fbbf24", fillDark: "rgba(245,158,11,0.16)", fillLight: "#fffbeb", borderDark: "rgba(251,191,36,0.48)", borderLight: "#fcd34d", textDark: "#fef3c7", textLight: "#78350f" },
    { stroke: "#f472b6", fillDark: "rgba(236,72,153,0.16)", fillLight: "#fdf2f8", borderDark: "rgba(244,114,182,0.48)", borderLight: "#f9a8d4", textDark: "#fce7f3", textLight: "#831843" },
    { stroke: "#34d399", fillDark: "rgba(16,185,129,0.16)", fillLight: "#ecfdf5", borderDark: "rgba(52,211,153,0.48)", borderLight: "#6ee7b7", textDark: "#d1fae5", textLight: "#064e3b" },
    { stroke: "#38bdf8", fillDark: "rgba(14,165,233,0.16)", fillLight: "#f0f9ff", borderDark: "rgba(56,189,248,0.48)", borderLight: "#7dd3fc", textDark: "#e0f2fe", textLight: "#0c4a6e" },
  ];

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) el.setAttribute(k, String(v));
    }
    return el;
  }

  function isDarkTheme() {
    return (document.documentElement.getAttribute("data-theme") || "dark") !== "light";
  }

  function wrapLines(text, maxChars, maxLines) {
    const clean = String(text || "").replace(/\s+/g, " ").trim();
    if (!clean) return [""];
    const words = clean.split(" ");
    const lines = [];
    let cur = "";
    for (const w of words) {
      if (!cur) {
        cur = w.length > maxChars ? w.slice(0, maxChars - 1) + "…" : w;
      } else if ((cur + " " + w).length <= maxChars) {
        cur += " " + w;
      } else {
        lines.push(cur);
        if (lines.length >= maxLines) break;
        cur = w.length > maxChars ? w.slice(0, maxChars - 1) + "…" : w;
      }
    }
    if (cur && lines.length < maxLines) lines.push(cur);
    if (lines.length === maxLines && words.join(" ").length > lines.join(" ").length + 2) {
      const last = lines[maxLines - 1];
      lines[maxLines - 1] = last.length >= maxChars ? last.slice(0, maxChars - 1) + "…" : last + "…";
    }
    return lines;
  }

  function buildAskPrompt(node, nodeMap, data) {
    const docName = node.doc_name || data.doc_name || "tài liệu";
    const parentNode = node.parent_id ? nodeMap[node.parent_id] : null;
    if (node.type === "notebook") {
      return `Tóm tắt tổng quan nội dung cốt lõi của các tài liệu đang bật trong sổ tay này?`;
    }
    if (node.type === "document") {
      return `Tóm tắt tổng quan nội dung chính của tài liệu "${docName}"?`;
    }
    if (node.type === "fact") {
      return `Trong tài liệu "${docName}", giải thích ngữ cảnh và ý nghĩa của số liệu "${node.full_label || node.label}"?`;
    }
    if (node.type === "concept" && parentNode) {
      return `Trong tài liệu "${docName}", giải thích chi tiết mục "${parentNode.full_label || parentNode.label}" liên quan đến "${node.full_label || node.label}"?`;
    }
    return `Trong tài liệu "${docName}", giải thích chi tiết và nêu số liệu chính của mục "${node.full_label || node.label}"?`;
  }

  function mount(container, data, opts = {}) {
    if (!container) return null;
    const nodes = Array.isArray(data?.nodes) ? data.nodes : [];
    const edges = Array.isArray(data?.edges) ? data.edges : [];
    if (!nodes.length) {
      container.innerHTML = `<div class="studio-empty">Không có dữ liệu nút để dựng sơ đồ tư duy.</div>`;
      return null;
    }

    const mode = opts.mode || "studio"; // "inline" | "studio" | "fullscreen"
    const heightPx = opts.height || (mode === "fullscreen" ? 640 : mode === "inline" ? 410 : 420);
    const onNodeClick = typeof opts.onNodeClick === "function" ? opts.onNodeClick : null;
    const onOpenStudio = typeof opts.onOpenStudio === "function" ? opts.onOpenStudio : null;

    // Build parent-children adjacency & branch palette index per top-level branch
    const nodeMap = {};
    const childrenByParent = {};
    nodes.forEach((n) => {
      nodeMap[n.id] = n;
      const p = n.parent_id || "__root__";
      if (!childrenByParent[p]) childrenByParent[p] = [];
      childrenByParent[p].push(n);
    });
    const rootNode = (childrenByParent["__root__"] && childrenByParent["__root__"][0]) || nodes[0];

    const branchIndex = {};
    function assignBranch(nid, bIdx) {
      branchIndex[nid] = bIdx;
      const kids = childrenByParent[nid] || [];
      kids.forEach((k) => assignBranch(k.id, bIdx));
    }
    (childrenByParent[rootNode.id] || []).forEach((child, idx) => {
      assignBranch(child.id, idx % BRANCH_PALETTE.length);
    });

    const semanticLinks = edges.filter((e) => e.kind === "semantic_link");

    // Collapse state: default crisp Google NotebookLM density
    // - If <= 20 nodes: expand all
    // - If > 20 nodes: expand root + highlighted paths (or first 2 level-1 branches' level-2 kids)
    const collapsed = new Set();
    const hasHighlighted = nodes.some((n) => n.highlighted);
    if (nodes.length > 20) {
      nodes.forEach((n) => {
        const kids = childrenByParent[n.id] || [];
        if (!kids.length) return;
        const lvl = Number(n.level || 0);
        if (lvl >= 1) {
          if (hasHighlighted && n.highlighted) return;
          if (lvl >= 2 || mode === "inline") {
            collapsed.add(n.id);
          } else if (lvl === 1 && (childrenByParent[rootNode.id] || []).length > 4) {
            collapsed.add(n.id);
          }
        }
      });
    }

    let showCrossLinks = semanticLinks.length > 0 && semanticLinks.length <= 8;
    let zoom = 1;
    let panX = 24;
    let panY = 24;
    let contentBounds = { width: 800, height: 400 };
    let isDragging = false;
    let dragStart = { x: 0, y: 0, panX: 0, panY: 0 };

    // Build wrapper shell
    container.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = `mm-canvas-shell mm-mode-${mode}`;

    const toolbar = document.createElement("div");
    toolbar.className = "mm-toolbar";
    const tel = data.telemetry || {};
    toolbar.innerHTML = `
      <div class="mm-toolbar-left">
        <span class="mm-tb-title" title="${esc(data.doc_name || "Sơ đồ tư duy")}">${esc(data.doc_name || "Sơ đồ tư duy")}</span>
        <span class="mm-tb-pill">${nodes.length} nút</span>
        ${data.focus_topic ? `<span class="mm-tb-pill accent">Chủ đề: ${esc(data.focus_topic)}</span>` : ""}
      </div>
      <div class="mm-toolbar-actions">
        <button type="button" class="mm-tb-btn" data-act="zoom-out" title="Thu nhỏ" aria-label="Thu nhỏ">−</button>
        <span class="mm-zoom-readout">100%</span>
        <button type="button" class="mm-tb-btn" data-act="zoom-in" title="Phóng to" aria-label="Phóng to">+</button>
        <button type="button" class="mm-tb-btn" data-act="fit" title="Căn vừa khung">Vừa khung</button>
        <button type="button" class="mm-tb-btn" data-act="expand-all" title="Mở toàn bộ nhánh">Mở hết</button>
        <button type="button" class="mm-tb-btn" data-act="collapse-all" title="Thu gọn về nhánh chính">Thu gọn</button>
        ${semanticLinks.length ? `<button type="button" class="mm-tb-btn ${showCrossLinks ? "active" : ""}" data-act="toggle-links" title="Bật/tắt liên kết ngữ nghĩa chéo Head 1">Liên kết H1 (${semanticLinks.length})</button>` : ""}
        <button type="button" class="mm-tb-btn" data-act="download-svg" title="Tải sơ đồ dạng ảnh vector SVG">Tải SVG</button>
        ${mode !== "fullscreen" ? `<button type="button" class="mm-tb-btn primary" data-act="fullscreen" title="Mở rộng toàn màn hình">Phóng to</button>` : ""}
        ${onOpenStudio && mode === "inline" ? `<button type="button" class="mm-tb-btn" data-act="open-studio" title="Đồng bộ sang Study Studio">Mở Studio</button>` : ""}
      </div>
    `;

    const stage = document.createElement("div");
    stage.className = "mm-stage";
    stage.style.height = mode === "fullscreen" ? "calc(100% - 86px)" : `${heightPx}px`;

    const svg = svgEl("svg", {
      class: "mm-svg-root",
      width: "100%",
      height: "100%",
      role: "img",
      "aria-label": `Sơ đồ tư duy tương tác cho ${data.doc_name || "tài liệu"}`,
    });
    const viewportG = svgEl("g", { class: "mm-viewport" });
    svg.appendChild(viewportG);
    stage.appendChild(svg);

    const tooltip = document.createElement("div");
    tooltip.className = "mm-hover-card hidden";
    stage.appendChild(tooltip);

    const hintBar = document.createElement("div");
    hintBar.className = "mm-hint-bar";
    const provNeural = ((tel.provenance || {}).neural || []).join(" • ") || "SA-CMS + TF-IDF/MMR";
    hintBar.innerHTML = `
      <span>Nhấn nút để hỏi AI (khóa nguồn) • Nhấn <b>+/−</b> để mở/thu nhánh • Kéo để di chuyển</span>
      <span class="mm-prov-chip">${esc(provNeural)}</span>
    `;

    wrap.appendChild(toolbar);
    wrap.appendChild(stage);
    wrap.appendChild(hintBar);
    container.appendChild(wrap);

    const zoomReadout = toolbar.querySelector(".mm-zoom-readout");

    function applyTransform() {
      viewportG.setAttribute("transform", `translate(${panX.toFixed(1)}, ${panY.toFixed(1)}) scale(${zoom.toFixed(3)})`);
      if (zoomReadout) zoomReadout.textContent = `${Math.round(zoom * 100)}%`;
    }

    function fitToStage() {
      const rect = stage.getBoundingClientRect();
      const sw = Math.max(280, rect.width || 620);
      const sh = Math.max(220, rect.height || heightPx);
      const pad = 28;
      const sx = (sw - pad * 2) / Math.max(1, contentBounds.width);
      const sy = (sh - pad * 2) / Math.max(1, contentBounds.height);
      zoom = Math.max(0.42, Math.min(1.08, Math.min(sx, sy)));
      panX = Math.max(16, (sw - contentBounds.width * zoom) / 2);
      panY = Math.max(16, (sh - contentBounds.height * zoom) / 2);
      applyTransform();
    }

    function countDescendants(nid) {
      let total = 0;
      const stack = [...(childrenByParent[nid] || [])];
      while (stack.length) {
        const cur = stack.pop();
        total++;
        const k = childrenByParent[cur.id] || [];
        for (const c of k) stack.push(c);
      }
      return total;
    }

    function computeLayout() {
      const dark = isDarkTheme();
      const H_GAP = 54;
      const V_GAP = 14;
      const placed = {};

      function measureNode(n) {
        const lvl = Number(n.level || 0);
        const isRoot = lvl === 0;
        const isConcept = n.type === "concept" || n.type === "fact";
        const maxChars = isRoot ? 26 : isConcept ? 24 : 26;
        const maxLines = isRoot ? 3 : 2;
        const lines = wrapLines(n.label || n.full_label, maxChars, maxLines);
        const longest = Math.max(...lines.map((l) => l.length), 6);
        const charW = isRoot ? 7.6 : isConcept ? 6.6 : 7.1;
        const hasToggle = (childrenByParent[n.id] || []).length > 0 && !isRoot;
        const padX = isRoot ? 28 : hasToggle ? 34 : 22;
        const w = Math.max(isRoot ? 156 : 112, Math.min(isRoot ? 250 : 230, Math.round(longest * charW + padX)));
        const lineH = isRoot ? 18 : isConcept ? 15 : 16;
        const hasKpi = Array.isArray(n.kpis) && n.kpis.length > 0 && !isConcept;
        const h = Math.max(isRoot ? 48 : isConcept ? 32 : 38, lines.length * lineH + (hasKpi ? 26 : 16));
        return { w, h, lines, hasKpi };
      }

      // 1. Measure visible subtree heights bottom-up
      const metrics = {};
      function measureTree(n) {
        const m = measureNode(n);
        const kids = collapsed.has(n.id) ? [] : (childrenByParent[n.id] || []);
        let kidsH = 0;
        if (kids.length) {
          kids.forEach((k, idx) => {
            measureTree(k);
            kidsH += metrics[k.id].subtreeH + (idx > 0 ? V_GAP : 0);
          });
        }
        metrics[n.id] = {
          ...m,
          kids,
          subtreeH: Math.max(m.h, kidsH),
        };
      }
      measureTree(rootNode);

      // 2. Assign X/Y coordinates top-down
      let maxX = 0;
      let maxY = 0;
      function placeTree(n, x, topY) {
        const m = metrics[n.id];
        const y = topY + (m.subtreeH - m.h) / 2;
        placed[n.id] = { node: n, x, y, w: m.w, h: m.h, lines: m.lines, hasKpi: m.hasKpi, dark };
        maxX = Math.max(maxX, x + m.w + 26);
        maxY = Math.max(maxY, y + m.h + 16);

        let curY = topY;
        if (m.kids.length) {
          const totalKidsH = m.kids.reduce((acc, k, idx) => acc + metrics[k.id].subtreeH + (idx > 0 ? V_GAP : 0), 0);
          curY = topY + Math.max(0, (m.subtreeH - totalKidsH) / 2);
          m.kids.forEach((k) => {
            placeTree(k, x + m.w + H_GAP, curY);
            curY += metrics[k.id].subtreeH + V_GAP;
          });
        }
      }
      placeTree(rootNode, 16, 16);

      contentBounds = { width: Math.max(320, maxX + 16), height: Math.max(200, maxY + 16) };
      return placed;
    }

    function renderGraph(autoFit) {
      const dark = isDarkTheme();
      const placed = computeLayout();
      viewportG.innerHTML = "";

      const edgeLayer = svgEl("g", { class: "mm-edge-layer" });
      const linkLayer = svgEl("g", { class: "mm-semantic-layer" });
      const nodeLayer = svgEl("g", { class: "mm-node-layer" });
      viewportG.appendChild(edgeLayer);
      viewportG.appendChild(linkLayer);
      viewportG.appendChild(nodeLayer);

      // 1. Hierarchical smooth cubic Bezier connectors
      for (const p of Object.values(placed)) {
        const pid = p.node.parent_id;
        if (!pid || !placed[pid]) continue;
        const parentP = placed[pid];
        const x1 = parentP.x + parentP.w;
        const y1 = parentP.y + parentP.h / 2;
        const x2 = p.x;
        const y2 = p.y + p.h / 2;
        const mx = x1 + (x2 - x1) * 0.52;
        const bIdx = branchIndex[p.node.id] ?? 0;
        const pal = BRANCH_PALETTE[bIdx % BRANCH_PALETTE.length];
        const isHl = Boolean(p.node.highlighted);

        const path = svgEl("path", {
          d: `M ${x1.toFixed(1)},${y1.toFixed(1)} C ${mx.toFixed(1)},${y1.toFixed(1)} ${mx.toFixed(1)},${y2.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`,
          fill: "none",
          stroke: pal.stroke,
          "stroke-opacity": isHl ? "0.95" : dark ? "0.52" : "0.65",
          "stroke-width": isHl ? "2.6" : p.node.type === "concept" ? "1.5" : "2.1",
          "stroke-linecap": "round",
        });
        edgeLayer.appendChild(path);
      }

      // 2. Optional Head 1 cross-section semantic arcs (between currently visible nodes)
      if (showCrossLinks) {
        semanticLinks.forEach((ed) => {
          const a = placed[ed.source];
          const b = placed[ed.target];
          if (!a || !b) return;
          const ax = a.x + a.w / 2;
          const ay = a.y + a.h / 2;
          const bx = b.x + b.w / 2;
          const by = b.y + b.h / 2;
          const curveX = Math.max(ax, bx) + 65;
          const midY = (ay + by) / 2;
          const arc = svgEl("path", {
            d: `M ${ax.toFixed(1)},${ay.toFixed(1)} Q ${curveX.toFixed(1)},${midY.toFixed(1)} ${bx.toFixed(1)},${by.toFixed(1)}`,
            fill: "none",
            stroke: dark ? "#c084fc" : "#7c3aed",
            "stroke-opacity": "0.55",
            "stroke-width": "1.5",
            "stroke-dasharray": "5 4",
          });
          linkLayer.appendChild(arc);
        });
      }

      // 3. Node Pills + Expand/Collapse Badges
      for (const p of Object.values(placed)) {
        const n = p.node;
        const lvl = Number(n.level || 0);
        const isRoot = lvl === 0;
        const isConcept = n.type === "concept" || n.type === "fact";
        const bIdx = branchIndex[n.id] ?? 0;
        const pal = BRANCH_PALETTE[bIdx % BRANCH_PALETTE.length];
        const allKids = childrenByParent[n.id] || [];
        const isCollapsed = collapsed.has(n.id);
        const isHl = Boolean(n.highlighted);

        const g = svgEl("g", {
          class: `mm-svg-node mm-svg-lvl-${lvl} ${isHl ? "is-highlighted" : ""}`,
          transform: `translate(${p.x.toFixed(1)}, ${p.y.toFixed(1)})`,
          style: "cursor:pointer;",
        });

        let fill, stroke, textColor;
        if (isRoot) {
          fill = dark ? "#312e81" : "#1d4ed8";
          stroke = dark ? "#818cf8" : "#1e40af";
          textColor = "#ffffff";
        } else if (isConcept) {
          fill = dark ? "rgba(255,255,255,0.04)" : "#ffffff";
          stroke = dark ? pal.borderDark : pal.borderLight;
          textColor = dark ? "#e4e4e7" : "#1f2937";
        } else {
          fill = dark ? pal.fillDark : pal.fillLight;
          stroke = isHl ? "#f59e0b" : dark ? pal.borderDark : pal.borderLight;
          textColor = dark ? pal.textDark : pal.textLight;
        }

        const rect = svgEl("rect", {
          x: 0,
          y: 0,
          width: p.w,
          height: p.h,
          rx: isRoot ? 14 : isConcept ? 999 : 11,
          ry: isRoot ? 14 : isConcept ? 999 : 11,
          fill,
          stroke,
          "stroke-width": isHl ? "2.4" : isRoot ? "1.8" : "1.3",
          "stroke-dasharray": isConcept ? "3 2" : "",
        });
        g.appendChild(rect);

        // Left accent dot on section/branch nodes
        if (!isRoot) {
          g.appendChild(
            svgEl("circle", {
              cx: 12,
              cy: p.h / 2,
              r: isConcept ? 3 : 3.8,
              fill: pal.stroke,
            })
          );
        }

        // Wrapped label lines
        const fontSize = isRoot ? 13 : isConcept ? 11.2 : 12;
        const lineH = isRoot ? 17 : isConcept ? 14.5 : 15.5;
        const textBlockH = p.lines.length * lineH;
        const startY = (p.hasKpi ? (p.h - 16 - textBlockH) / 2 : (p.h - textBlockH) / 2) + fontSize - 1;
        const textX = isRoot ? p.w / 2 : 22;

        p.lines.forEach((ln, idx) => {
          const t = svgEl("text", {
            x: textX,
            y: (startY + idx * lineH).toFixed(1),
            fill: textColor,
            "font-size": fontSize,
            "font-weight": isRoot ? "700" : isConcept ? "500" : "600",
            "text-anchor": isRoot ? "middle" : "start",
            "font-family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
          });
          t.textContent = ln;
          g.appendChild(t);
        });

        // Subtle KPI chip line on section nodes if present
        if (p.hasKpi) {
          const kpiStr = n.kpis.slice(0, 2).join(" • ").slice(0, 28);
          const kt = svgEl("text", {
            x: 22,
            y: (p.h - 6).toFixed(1),
            fill: dark ? "#34d399" : "#047857",
            "font-size": "10",
            "font-weight": "600",
            "font-family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
          });
          kt.textContent = kpiStr;
          g.appendChild(kt);
        }

        // Click node -> ask DocChat grounded question
        g.addEventListener("click", (ev) => {
          ev.stopPropagation();
          if (onNodeClick) {
            onNodeClick(n, buildAskPrompt(n, nodeMap, data));
          }
        });

        // Hover tooltip
        g.addEventListener("mouseenter", () => {
          const kpiBadges = (n.kpis || []).map((k) => `<span class="mm-kpi-chip">${esc(k)}</span>`).join("");
          tooltip.innerHTML = `
            <div class="mm-hover-head">
              <strong>${esc(n.full_label || n.label)}</strong>
              ${n.page_start ? `<span class="mm-hover-pg">tr.${esc(n.page_start)}</span>` : ""}
            </div>
            ${n.doc_name && n.type !== "notebook" ? `<div class="mm-hover-doc">${esc(n.doc_name)}</div>` : ""}
            ${n.summary ? `<div class="mm-hover-sum">${esc(n.summary)}</div>` : ""}
            ${kpiBadges ? `<div class="mm-kpi-row">${kpiBadges}</div>` : ""}
            <div class="mm-hover-cta">Nhấn vào nút để hỏi AI về mục này</div>
          `;
          tooltip.classList.remove("hidden");
        });
        g.addEventListener("mouseleave", () => {
          tooltip.classList.add("hidden");
        });

        nodeLayer.appendChild(g);

        // Expand / Collapse toggle button on right edge of parent nodes
        if (allKids.length > 0 && !isRoot) {
          const toggleG = svgEl("g", {
            class: "mm-toggle-btn",
            transform: `translate(${(p.x + p.w + 1).toFixed(1)}, ${(p.y + p.h / 2).toFixed(1)})`,
            style: "cursor:pointer;",
          });
          const badgeR = isCollapsed ? 11 : 9;
          toggleG.appendChild(
            svgEl("circle", {
              cx: 0,
              cy: 0,
              r: badgeR,
              fill: isCollapsed ? pal.stroke : dark ? "#18181b" : "#ffffff",
              stroke: pal.stroke,
              "stroke-width": "1.6",
            })
          );
          const lbl = svgEl("text", {
            x: 0,
            y: 3.5,
            fill: isCollapsed ? "#09090b" : pal.stroke,
            "font-size": isCollapsed ? "9.5" : "12",
            "font-weight": "700",
            "text-anchor": "middle",
            "font-family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
          });
          const descCount = countDescendants(n.id);
          lbl.textContent = isCollapsed ? `+${descCount > 9 ? "9+" : descCount}` : "−";
          toggleG.appendChild(lbl);
          toggleG.addEventListener("click", (ev) => {
            ev.stopPropagation();
            if (collapsed.has(n.id)) collapsed.delete(n.id);
            else collapsed.add(n.id);
            renderGraph(false);
          });
          nodeLayer.appendChild(toggleG);
        }
      }

      if (autoFit) {
        requestAnimationFrame(fitToStage);
      } else {
        applyTransform();
      }
    }

    // Leak-free Pointer Events Pan & Zoom interactions
    stage.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      if (e.target.closest(".mm-svg-node, .mm-toggle-btn")) return;
      isDragging = true;
      stage.classList.add("is-grabbing");
      if (typeof stage.setPointerCapture === "function") {
        try {
          stage.setPointerCapture(e.pointerId);
        } catch {}
      }
      dragStart = { x: e.clientX, y: e.clientY, panX, panY };
    });
    stage.addEventListener("pointermove", (e) => {
      if (!isDragging) return;
      panX = dragStart.panX + (e.clientX - dragStart.x);
      panY = dragStart.panY + (e.clientY - dragStart.y);
      applyTransform();
    });
    const stopDrag = (e) => {
      if (!isDragging) return;
      isDragging = false;
      stage.classList.remove("is-grabbing");
      if (e && typeof stage.releasePointerCapture === "function") {
        try {
          stage.releasePointerCapture(e.pointerId);
        } catch {}
      }
    };
    stage.addEventListener("pointerup", stopDrag);
    stage.addEventListener("pointercancel", stopDrag);

    stage.addEventListener(
      "wheel",
      (e) => {
        if (!e.ctrlKey && mode !== "fullscreen") return;
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 0.89;
        const rect = stage.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const nextZoom = Math.max(0.35, Math.min(2.2, zoom * factor));
        panX = mx - ((mx - panX) * nextZoom) / zoom;
        panY = my - ((my - panY) * nextZoom) / zoom;
        zoom = nextZoom;
        applyTransform();
      },
      { passive: false }
    );

    // Toolbar actions
    toolbar.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-act]");
      if (!btn) return;
      const act = btn.getAttribute("data-act");
      if (act === "zoom-in") {
        zoom = Math.min(2.2, zoom * 1.18);
        applyTransform();
      } else if (act === "zoom-out") {
        zoom = Math.max(0.35, zoom * 0.84);
        applyTransform();
      } else if (act === "fit") {
        fitToStage();
      } else if (act === "expand-all") {
        collapsed.clear();
        renderGraph(true);
      } else if (act === "collapse-all") {
        collapsed.clear();
        nodes.forEach((n) => {
          if (Number(n.level || 0) >= 1 && (childrenByParent[n.id] || []).length > 0) {
            collapsed.add(n.id);
          }
        });
        renderGraph(true);
      } else if (act === "toggle-links") {
        showCrossLinks = !showCrossLinks;
        btn.classList.toggle("active", showCrossLinks);
        renderGraph(false);
      } else if (act === "fullscreen") {
        openFullscreen(data, { onNodeClick });
      } else if (act === "open-studio" && onOpenStudio) {
        onOpenStudio(data);
      } else if (act === "download-svg") {
        const dark = isDarkTheme();
        const clone = svg.cloneNode(true);
        const vp = clone.querySelector(".mm-viewport");
        if (vp) vp.setAttribute("transform", "translate(16, 16) scale(1)");
        clone.setAttribute("xmlns", SVG_NS);
        clone.setAttribute("width", String(Math.ceil(contentBounds.width + 32)));
        clone.setAttribute("height", String(Math.ceil(contentBounds.height + 32)));
        clone.setAttribute("viewBox", `0 0 ${Math.ceil(contentBounds.width + 32)} ${Math.ceil(contentBounds.height + 32)}`);
        const bgRect = svgEl("rect", {
          x: 0,
          y: 0,
          width: "100%",
          height: "100%",
          fill: dark ? "#0d1017" : "#f8fafc",
        });
        clone.insertBefore(bgRect, clone.firstChild);
        const blob = new Blob([new XMLSerializer().serializeToString(clone)], { type: "image/svg+xml;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `struct-hope-mindmap-${Date.now()}.svg`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }
    });

    renderGraph(true);

    // Auto-refresh inline/studio/fullscreen SVG palette when Dark/Light theme flips (self-disconnecting)
    if (typeof MutationObserver !== "undefined") {
      const themeObs = new MutationObserver(() => {
        if (!container.isConnected) {
          themeObs.disconnect();
          return;
        }
        renderGraph(false);
      });
      themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    }

    return {
      rerender: () => renderGraph(true),
      fit: fitToStage,
    };
  }

  function openFullscreen(data, opts = {}) {
    let modal = document.getElementById("mindmapFullscreenModal");
    if (!modal) {
      modal = document.createElement("div");
      modal.id = "mindmapFullscreenModal";
      modal.className = "modal-backdrop mm-fullscreen-backdrop hidden";
      modal.setAttribute("role", "dialog");
      modal.setAttribute("aria-modal", "true");
      modal.innerHTML = `
        <div class="mm-fullscreen-card">
          <div class="mm-fullscreen-head">
            <div>
              <div id="mmFsTitle" class="modal-title">Sơ đồ tư duy tương tác</div>
              <div id="mmFsSub" class="modal-subtitle">Struct-HOPE NotebookLM Offline • 100% Zero-LLM</div>
            </div>
            <button id="mmFsCloseBtn" class="icon-btn" type="button" title="Đóng (Esc)" aria-label="Đóng sơ đồ toàn màn hình">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            </button>
          </div>
          <div id="mmFsHost" class="mm-fullscreen-host"></div>
        </div>
      `;
      document.body.appendChild(modal);
      modal.querySelector("#mmFsCloseBtn").addEventListener("click", () => modal.classList.add("hidden"));
      modal.addEventListener("click", (e) => {
        if (e.target === modal) modal.classList.add("hidden");
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !modal.classList.contains("hidden")) {
          modal.classList.add("hidden");
        }
      });
    }
    const titleEl = modal.querySelector("#mmFsTitle");
    const subEl = modal.querySelector("#mmFsSub");
    const hostEl = modal.querySelector("#mmFsHost");
    if (titleEl) titleEl.textContent = data?.doc_name ? `Sơ đồ tư duy — ${data.doc_name}` : "Sơ đồ tư duy tương tác";
    const tel = data?.telemetry || {};
    if (subEl) {
      subEl.textContent = `${tel.node_count || (data?.nodes || []).length} nút • ${tel.cross_links || 0} liên kết chéo Head 1 • Cuộn Ctrl+Wheel để thu phóng`;
    }
    modal.classList.remove("hidden");
    mount(hostEl, data, {
      mode: "fullscreen",
      onNodeClick: (node, prompt) => {
        modal.classList.add("hidden");
        if (typeof opts.onNodeClick === "function") opts.onNodeClick(node, prompt);
      },
    });
  }

  window.HopeMindmapCanvas = {
    mount,
    openFullscreen,
  };
})();
