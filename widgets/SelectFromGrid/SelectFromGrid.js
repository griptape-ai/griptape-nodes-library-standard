import { CARD_HUES, CARD_HEIGHTS, injectStyles } from './_styles.js';
import { mkIcon } from './_icons.js';
import { createToolbar } from './_toolbar.js';
import { createViewer } from './_viewer.js';

// ── SelectFromGrid widget ──────────────────────────────────────────────────────
//
// Displays a list of items as a clickable grid. The user selects items by
// clicking or drag-selecting (lasso); the selection is written back to the
// node via onChange as `selected_indices`. The toolbar's fullscreen button, or
// the one on each cell's hover, opens a fullscreen viewer (_viewer.js) that
// shares the same selection.
//
// VALUE SHAPE (ParameterDict "grid")
// ─────────────────────────────────
//   items            array   Serialised list items (set by the Python node).
//   selected_indices array   Zero-based indices of currently selected items.
//   columns          number  Number of columns (1–8). User-adjustable via slider.
//   flatten          boolean Show the items of nested lists as their own cells (default true). The Python node
//                            applies it; the toolbar checkbox appears only when settings.can_flatten is true.
//   layout           string  "grid" | "masonry" | "list". User-adjustable via toggle. "list" is one line of text per item.
//   settings         object  Node-author configuration — not shown to the user.
//
// SETTINGS (set once in the Python node, preserved across list updates)
// ─────────────────────────────────────────────────────────────────────
//   multi_select  boolean  (default: true)
//     true  — multiple items can be selected; lasso drag-select is enabled.
//     false — at most one item may be selected at a time; lasso is disabled.
//   selectable    boolean  (default: true)
//     false — display only: clicking and lasso do nothing, and the selection count, Clear button
//             and the fullscreen viewer's select controls are hidden. Columns, layout, labels
//             and fullscreen still work.
//
// PYTHON USAGE EXAMPLE
// ─────────────────────
//   # Subclass SelectFromGrid and change a setting in __init__:
//
//   class PickOneImage(SelectFromGrid):
//       def __init__(self, name: str, metadata: dict | None = None) -> None:
//           super().__init__(name, metadata)
//           self.grid_param.default_value["settings"] = {"multi_select": False}
//
// ITEM TYPES (produced by select_from_grid.py _serialize_item)
// ─────────────────────────────────────────────────────────────
//   { type: "image", url: string }
//   { type: "video", url: string }
//   { type: "audio", url: string }
//   { type: "dict",  value: string }   — formatted JSON
//   { type: "text",  value: string }   — rendered as a styled quote card
//   Any item may also carry an optional "label" string displayed as an overlay.

export default function SelectFromGrid(container, props) {
  // ── Mount guard ───────────────────────────────────────────────────────────
  if (container._sfgInst?.wrapper?.isConnected) {
    container._sfgInst.handleUpdate(props);
    return { cleanup: container._sfgInst.cleanup, update: container._sfgInst.handleUpdate };
  }
  // A stale instance may still own an open fullscreen overlay and its key listener
  if (container._sfgInst) container._sfgInst.cleanup();

  injectStyles();

  // ── State ─────────────────────────────────────────────────────────────────
  let latestValue = props.value || {};
  let onChangeRef = props.onChange;
  let isDisabled  = props.disabled || false;

  let items           = latestValue.items           || [];
  let selectedIndices = latestValue.selected_indices || [];
  let columns         = latestValue.columns          || 3;
  let layout          = latestValue.layout           || "grid";
  let multiSelect     = (latestValue.settings?.multi_select) !== false;
  let selectable      = (latestValue.settings?.selectable) !== false;
  let showLabels      = latestValue.show_labels !== false;
  let labelSize       = latestValue.label_size  || 10;
  let flatten         = latestValue.flatten !== false;
  let canFlatten      = latestValue.settings?.can_flatten === true;

  // ── DOM: wrapper ──────────────────────────────────────────────────────────
  const wrapper = document.createElement("div");
  wrapper.className = "sfg-widget nodrag nowheel";

  // ── Toolbar ───────────────────────────────────────────────────────────────
  const { controls, colSlider, colVal, gridBtn, masonryBtn, listBtn, countEl, clearBtn,
          labelsBtn, flattenBtn, labelSizeSlider, labelSizeVal, fullscreenBtn, setDisabled } =
    createToolbar({
      layout, columns, isDisabled, showLabels, labelSize, flatten, canFlatten,
      onColumnsChange(n) { columns = n; renderGrid(/* skeleton */ true); },
      onColumnsCommit(n) { columns = n; animateGridChange(); emitChange(); },
      onLayoutChange(l)  { layout = l; animateGridChange(); emitChange(); },
      onClear()          {
        if (selectedIndices.length === 0) return;
        setSelection([]);
      },
      onLabelsToggle(v)  {
        showLabels = v;
        wrapper.classList.toggle("sfg-hide-labels", !showLabels);
        emitChange();
      },
      onFlattenToggle(v) {
        flatten = v;
        emitChange();
      },
      onLabelSizeChange(n) {
        labelSize = n;
        wrapper.style.setProperty("--sfg-label-size", n + "px");
      },
      onLabelSizeCommit(n) {
        labelSize = n;
        emitChange();
      },
      onCopy(btn) {
        // The selection if there is one, otherwise everything.
        const picked = selectedIndices.length ? selectedIndices : items.map((_, i) => i);
        copyText(picked.filter((i) => items[i]).map((i) => listRowText(items[i])).join("\n"), btn);
      },
      onFullscreen() {
        viewer.open(selectedIndices.length ? selectedIndices[0] : 0);
      },
    });

  const viewer = createViewer({
    getItems:      () => items,
    getSelected:   () => selectedIndices,
    isMultiSelect: () => multiSelect,
    isDisabled:    () => isDisabled,
    isSelectable:  () => selectable,
    onToggle:      (idx) => toggleSelection(idx),
    onRemove:      (idx) => setSelection(selectedIndices.filter((i) => i !== idx)),
  });

  wrapper.appendChild(controls);
  if (!showLabels) wrapper.classList.add("sfg-hide-labels");
  wrapper.style.setProperty("--sfg-label-size", labelSize + "px");

  // ── DOM: grid ─────────────────────────────────────────────────────────────
  const grid = document.createElement("div");
  grid.className = "sfg-grid";
  wrapper.appendChild(grid);

  container.appendChild(wrapper);

  // ── Helpers ───────────────────────────────────────────────────────────────
  function emitChange() {
    onChangeRef({
      ...(latestValue || {}),
      items,
      selected_indices: selectedIndices,
      columns,
      layout,
      show_labels: showLabels,
      label_size:  labelSize,
      flatten,
    });
  }

  function syncSelectionClasses() {
    grid.querySelectorAll(".sfg-cell").forEach((cell) => {
      cell.classList.toggle("selected", selectedIndices.includes(parseInt(cell.dataset.idx, 10)));
    });
  }

  function setSelection(indices) {
    selectedIndices = indices;
    syncSelectionClasses();
    updateCount();
    emitChange();
    viewer.refresh();
  }

  // Click semantics: toggle in multi-select; in single-select, picking another replaces it.
  function toggleSelection(idx) {
    if (!selectable) return;
    const alreadySelected = selectedIndices.includes(idx);
    if (multiSelect) {
      setSelection(alreadySelected ? selectedIndices.filter((i) => i !== idx) : [...selectedIndices, idx]);
    } else {
      setSelection(alreadySelected ? [] : [idx]);
    }
  }

  function updateCount() {
    const has = selectedIndices.length > 0;
    countEl.textContent = has ? `${selectedIndices.length} selected` : "";
    countEl.classList.toggle("active", has);
    clearBtn.classList.toggle("active", has);
    grid.classList.toggle("has-selection", has);
  }

  function updateGridRows() {
    // Set grid-auto-rows to the pixel column width so cells are always 1:1.
    // CSS aspect-ratio on grid items is unreliable for row-track sizing cross-browser.
    const gap = 5;
    const w   = grid.clientWidth;
    const rowH = (w - (columns - 1) * gap) / columns;
    grid.style.gridAutoRows = rowH > 0 ? `${rowH}px` : "";
  }

  function applyGridLayout() {
    const isMasonry = layout === "masonry";
    const isList    = layout === "list";
    grid.classList.toggle("layout-masonry", isMasonry);
    grid.classList.toggle("layout-list", isList);
    wrapper.classList.toggle("sfg-list-mode", isList);
    if (isMasonry || isList) {
      grid.style.gridTemplateColumns = "";
      grid.style.gridAutoRows = "";
    } else {
      grid.style.gridTemplateColumns = `repeat(${columns}, 1fr)`;
      updateGridRows();
    }
  }

  // Keep grid rows square when the node is resized
  const gridRO = new ResizeObserver(() => { if (layout === "grid") updateGridRows(); });
  gridRO.observe(grid);

  // Lazy-hydrate media cells as they scroll into view
  const cellObserver = new IntersectionObserver(
    (entries) => entries.forEach(({ isIntersecting, target }) => {
      if (isIntersecting) hydrateCell(target);
    }),
    { root: grid, rootMargin: "300px 0px", threshold: 0 }
  );

  function mkSpinner() {
    const s = document.createElement("div");
    s.className = "sfg-spinner";
    s.appendChild(mkIcon("loader-circle", 22));
    return s;
  }

  function buildCellContent(cell, item, idx, skeleton = false) {
    cell.dataset.idx = idx;
    const inner = document.createElement("div");
    inner.className = "sfg-cell-inner";

    if (skeleton) {
      inner.style.background = `hsla(${CARD_HUES[idx % CARD_HUES.length]}, 22%, 50%, 0.09)`;
      if (layout === "masonry") inner.style.minHeight = CARD_HEIGHTS[idx % CARD_HEIGHTS.length] + "px";
      cell.appendChild(inner);
      return;
    }

    const isMedia = item.type === "image" || item.type === "video" || item.type === "audio";

    if (isMedia) {
      // Spinner placeholder only — media element created lazily by cellObserver
      inner.classList.add("sfg-loading");
      inner.appendChild(mkSpinner());
    } else {
      switch (item.type) {
        case "dict": {
          const dictEl = document.createElement("div");
          dictEl.className   = "sfg-dict-card";
          dictEl.textContent = item.value || "{}";
          inner.appendChild(dictEl);
          break;
        }
        default: {
          const hue  = CARD_HUES[idx % CARD_HUES.length];
          const card = document.createElement("div");
          card.className        = "sfg-quote-card";
          card.style.background = `hsla(${hue}, 22%, 50%, 0.09)`;
          if (layout === "masonry") card.style.minHeight = CARD_HEIGHTS[idx % CARD_HEIGHTS.length] + "px";
          const textEl = document.createElement("div");
          textEl.className   = "sfg-quote-text";
          textEl.textContent = item.value !== undefined ? String(item.value) : (item.label || "");
          card.appendChild(textEl);
          inner.appendChild(card);
          break;
        }
      }
    }

    cell.appendChild(inner);

    const expandBtn = document.createElement("button");
    expandBtn.type = "button";
    expandBtn.className = "sfg-expand-btn";
    expandBtn.title = "View fullscreen";
    expandBtn.appendChild(mkIcon("maximize-2", 12));
    // Stop here so the grid doesn't treat the press as a selection click or lasso start
    expandBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    expandBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      viewer.open(idx);
    });
    cell.appendChild(expandBtn);

    if (item.label) {
      const lbl = document.createElement("div");
      lbl.className   = "sfg-item-label";
      lbl.textContent = item.label;
      cell.appendChild(lbl);
    }

    if (isMedia) cellObserver.observe(cell);
  }

  function hydrateCell(cell) {
    if (cell.dataset.hydrated === "true") return;

    const idx  = parseInt(cell.dataset.idx, 10);
    const item = items[idx];
    if (!item) return;

    // If the URL hasn't arrived yet (phase-1 placeholder), wait — phase 2 will
    // trigger a full renderGrid() which rebuilds the cell with the real URL.
    if ((item.type === "image" || item.type === "video") && !item.url) return;

    cell.dataset.hydrated = "true";
    cellObserver.unobserve(cell);

    const inner   = cell.querySelector(".sfg-cell-inner");
    if (!inner) return;
    const spinner = inner.querySelector(".sfg-spinner");

    const fadeOutSpinner = () => {
      if (!spinner) return;
      spinner.style.opacity = "0";
      spinner.addEventListener("transitionend", () => spinner.remove(), { once: true });
    };

    const showError = () => {
      inner.classList.remove("sfg-loading");
      if (spinner) spinner.remove();
      const card = document.createElement("div");
      card.className = "sfg-error-card";
      card.appendChild(mkIcon("alert-circle", 28));
      inner.appendChild(card);
    };

    switch (item.type) {
      case "image": {
        const img    = document.createElement("img");
        img.src      = item.url;
        img.alt      = item.label || "";
        img.decoding = "async";
        img.addEventListener("load", () => {
          inner.classList.remove("sfg-loading");
          img.classList.add("sfg-loaded");
          fadeOutSpinner();
        });
        img.addEventListener("error", showError);
        inner.appendChild(img);
        break;
      }
      case "video": {
        const vid       = document.createElement("video");
        vid.src         = item.url;
        if (item.thumbnail) vid.poster = item.thumbnail;
        vid.muted       = true;
        vid.loop        = true;
        vid.playsInline = true;
        vid.preload     = "metadata";
        vid.addEventListener("loadedmetadata", () => {
          inner.classList.remove("sfg-loading");
          vid.currentTime = 0.001;
          vid.classList.add("sfg-loaded");
          fadeOutSpinner();
        });
        vid.addEventListener("error", showError);
        cell.addEventListener("mouseenter", () => void vid.play().catch(() => {}));
        cell.addEventListener("mouseleave", () => { vid.pause(); vid.currentTime = 0; });
        inner.appendChild(vid);
        break;
      }
      case "audio": {
        inner.classList.remove("sfg-loading");
        if (spinner) spinner.remove();
        const card = document.createElement("div");
        card.className = "sfg-audio-card";
        card.appendChild(mkIcon("music", 28));
        if (item.url) {
          const audio    = document.createElement("audio");
          audio.src      = item.url;
          audio.controls = true;
          audio.addEventListener("pointerdown", (e) => e.stopPropagation());
          audio.addEventListener("click",       (e) => e.stopPropagation());
          audio.addEventListener("error", () => {
            card.replaceWith((() => {
              const e = document.createElement("div");
              e.className = "sfg-error-card";
              e.appendChild(mkIcon("alert-circle", 28));
              return e;
            })());
          });
          card.appendChild(audio);
        }
        inner.appendChild(card);
        break;
      }
    }
  }

  function animateGridChange() {
    const cells = [...grid.querySelectorAll(".sfg-cell")];
    const EXIT_MS = 110;

    // Phase 1 — scale + fade existing cells out with a short stagger
    cells.forEach((cell, i) => {
      const delay = Math.min(i * 6, 40);
      cell.style.transition =
        `opacity ${EXIT_MS}ms ease ${delay}ms, transform ${EXIT_MS}ms ease ${delay}ms`;
      cell.style.opacity   = "0";
      cell.style.transform = "scale(0.82)";
    });

    setTimeout(() => {
      renderGrid();

      // Phase 3 — start new cells invisible/shrunk, then animate in with stagger
      const entering = [...grid.querySelectorAll(".sfg-cell")];
      entering.forEach((cell) => {
        cell.style.transition = "none";
        cell.style.opacity    = "0";
        cell.style.transform  = "scale(0.88)";
      });

      // Two rAF passes ensure the browser has committed the hidden state
      // before we start the entering transition.
      requestAnimationFrame(() => requestAnimationFrame(() => {
        entering.forEach((cell, i) => {
          const delay = Math.min(i * 12, 90);
          cell.style.transition =
            `opacity 0.2s ease ${delay}ms, transform 0.22s cubic-bezier(0.34,1.56,0.64,1) ${delay}ms`;
          cell.style.opacity   = "";
          cell.style.transform = "";
        });
      }));
    }, EXIT_MS + Math.min(cells.length * 6, 40) + 20);
  }

  // One line of text per item: the source path for media, compact JSON for a dict, the text itself otherwise.
  function listRowText(item) {
    switch (item.type) {
      case "image":
      case "video":
      case "audio":
        return item.source || item.label || item.url || "";
      case "dict":
        try { return JSON.stringify(JSON.parse(item.value)); } catch { return item.value || "{}"; }
      default:
        return item.value !== undefined ? String(item.value) : (item.label || "");
    }
  }

  // Briefly swaps a button's icon for a check so the copy is visible. A second copy restarts the timer
  // and always restores a fresh copy icon, so the check can't get stuck.
  function flashCopied(btn) {
    clearTimeout(btn._copiedTimer);
    btn.replaceChildren(mkIcon("check", 12));
    btn._copiedTimer = setTimeout(() => btn.replaceChildren(mkIcon("copy", 12)), 1000);
  }

  function copyText(text, btn) {
    const done = () => flashCopied(btn);
    const legacy = () => {
      // Fallback for hosts where the async clipboard API is blocked.
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.cssText = "position:fixed;opacity:0;";
      document.body.appendChild(ta);
      ta.select();
      try { if (document.execCommand("copy")) done(); } finally { ta.remove(); }
    };
    if (navigator.clipboard?.writeText) navigator.clipboard.writeText(text).then(done, legacy);
    else legacy();
  }

  function renderGrid(skeleton = false) {
    grid.innerHTML = "";
    applyGridLayout();

    if (items.length === 0) {
      const empty = document.createElement("div");
      empty.className   = "sfg-empty";
      empty.textContent = "Connect a list to display items here";
      grid.appendChild(empty);
      updateCount();
      return;
    }

    if (layout === "list") {
      items.forEach((item, idx) => {
        const row = document.createElement("div");
        row.className = "sfg-cell sfg-list-row" + (selectedIndices.includes(idx) ? " selected" : "");
        row.dataset.idx = idx;
        const text = document.createElement("span");
        text.textContent = listRowText(item);
        row.appendChild(text);
        const copy = document.createElement("button");
        copy.type = "button";
        copy.className = "sfg-copy-btn";
        copy.title = "Copy";
        copy.appendChild(mkIcon("copy", 12));
        // Stop here so the grid doesn't treat the press as a selection click or lasso start
        copy.addEventListener("pointerdown", (e) => e.stopPropagation());
        copy.addEventListener("click", (e) => {
          e.stopPropagation();
          copyText(listRowText(item), copy);
        });
        row.appendChild(copy);
        grid.appendChild(row);
      });
    } else if (layout === "masonry") {
      const cols = Array.from({ length: columns }, () => {
        const col = document.createElement("div");
        col.className = "sfg-masonry-col";
        grid.appendChild(col);
        return col;
      });
      items.forEach((item, idx) => {
        const cell = document.createElement("div");
        cell.className = "sfg-cell" + (selectedIndices.includes(idx) ? " selected" : "");
        buildCellContent(cell, item, idx, skeleton);
        cols[idx % columns].appendChild(cell);
      });
    } else {
      items.forEach((item, idx) => {
        const cell = document.createElement("div");
        cell.className = "sfg-cell" + (selectedIndices.includes(idx) ? " selected" : "");
        buildCellContent(cell, item, idx, skeleton);
        grid.appendChild(cell);
      });
    }

    updateCount();
  }

  // Allow the grid to scroll without React Flow intercepting wheel events
  grid.addEventListener("wheel", (e) => { e.stopPropagation(); }, { passive: true });

  // ── Box-select / click via event delegation ───────────────────────────────
  let dragState = null;
  const DRAG_THRESHOLD = 5;

  function findCellEl(el) {
    while (el && el !== grid) {
      if (el.classList.contains("sfg-cell")) return el;
      el = el.parentElement;
    }
    return null;
  }

  // Convert a viewport point to the grid's local (pre-transform) coordinate space.
  // When React Flow zooms the canvas it applies a CSS scale to an ancestor; all
  // getBoundingClientRect values are in post-scale screen pixels, but CSS position
  // values (left/top) and scrollLeft/scrollTop are in pre-scale local pixels.
  function clientToLocal(clientX, clientY) {
    const gr    = grid.getBoundingClientRect();
    const scale = gr.width > 0 ? gr.width / grid.offsetWidth : 1;
    return {
      x: (clientX - gr.left) / scale + grid.scrollLeft,
      y: (clientY - gr.top)  / scale + grid.scrollTop,
    };
  }

  // Return a cell's rect in the same local coordinate space as clientToLocal.
  function cellLocalRect(cell) {
    const cr    = cell.getBoundingClientRect();
    const gr    = grid.getBoundingClientRect();
    const scale = gr.width > 0 ? gr.width / grid.offsetWidth : 1;
    return {
      left:   (cr.left - gr.left) / scale + grid.scrollLeft,
      top:    (cr.top  - gr.top)  / scale + grid.scrollTop,
      width:  cr.width  / scale,
      height: cr.height / scale,
    };
  }

  grid.addEventListener("pointerdown", (e) => {
    if (isDisabled || e.button !== 0) return;
    e.stopPropagation();

    const { x: startX, y: startY } = clientToLocal(e.clientX, e.clientY);

    // Lasso is only created in multi-select mode
    let lasso = null;
    if (multiSelect && selectable) {
      lasso = document.createElement("div");
      lasso.className = "sfg-lasso";
      Object.assign(lasso.style, { left: startX + "px", top: startY + "px", width: "0", height: "0" });
      grid.appendChild(lasso);
    }

    dragState = { startX, startY, lasso, dragging: false, startCell: findCellEl(e.target) };
    grid.setPointerCapture(e.pointerId);
  });

  grid.addEventListener("pointermove", (e) => {
    if (!dragState) return;
    const { x: curX, y: curY } = clientToLocal(e.clientX, e.clientY);
    const dx = curX - dragState.startX;
    const dy = curY - dragState.startY;

    if (!dragState.dragging && Math.hypot(dx, dy) > DRAG_THRESHOLD) dragState.dragging = true;

    if (dragState.dragging && dragState.lasso) {
      const selLeft   = Math.min(dragState.startX, curX);
      const selTop    = Math.min(dragState.startY, curY);
      const selRight  = Math.max(dragState.startX, curX);
      const selBottom = Math.max(dragState.startY, curY);

      Object.assign(dragState.lasso.style, {
        left:   selLeft  + "px",
        top:    selTop   + "px",
        width:  Math.abs(dx) + "px",
        height: Math.abs(dy) + "px",
      });

      grid.querySelectorAll(".sfg-cell").forEach((cell) => {
        const { left: cLeft, top: cTop, width: cW, height: cH } = cellLocalRect(cell);
        const overlaps = cLeft < selRight  && (cLeft + cW) > selLeft &&
                         cTop  < selBottom && (cTop  + cH) > selTop;
        const idx = parseInt(cell.dataset.idx, 10);
        cell.classList.toggle("pending", overlaps && !selectedIndices.includes(idx));
      });
    }
  });

  grid.addEventListener("pointerup", (e) => {
    if (!dragState) return;
    if (dragState.lasso) dragState.lasso.remove();
    grid.querySelectorAll(".sfg-cell.pending").forEach((c) => c.classList.remove("pending"));

    if (dragState.dragging && dragState.lasso) {
      // Multi-select lasso: add all cells in the rect to the selection
      const { x: curX, y: curY } = clientToLocal(e.clientX, e.clientY);
      const selLeft   = Math.min(dragState.startX, curX);
      const selTop    = Math.min(dragState.startY, curY);
      const selRight  = Math.max(dragState.startX, curX);
      const selBottom = Math.max(dragState.startY, curY);

      let changed = false;
      grid.querySelectorAll(".sfg-cell").forEach((cell) => {
        const { left: cLeft, top: cTop, width: cW, height: cH } = cellLocalRect(cell);
        if (cLeft < selRight && (cLeft + cW) > selLeft &&
            cTop  < selBottom && (cTop  + cH) > selTop) {
          const idx = parseInt(cell.dataset.idx, 10);
          if (!isNaN(idx) && !selectedIndices.includes(idx)) {
            selectedIndices = [...selectedIndices, idx];
            cell.classList.add("selected");
            changed = true;
          }
        }
      });

      if (changed) { updateCount(); emitChange(); viewer.refresh(); }
    } else if (!dragState.dragging && dragState.startCell) {
      const idx = parseInt(dragState.startCell.dataset.idx, 10);
      if (!isNaN(idx)) toggleSelection(idx);
    }

    dragState = null;
  });

  grid.addEventListener("pointercancel", () => {
    if (dragState) {
      if (dragState.lasso) dragState.lasso.remove();
      grid.querySelectorAll(".sfg-cell.pending").forEach((c) => c.classList.remove("pending"));
      dragState = null;
    }
  });

  // Display-only grids drop the selection chrome. The count normally pushes fullscreen to the right edge.
  function applySelectable() {
    countEl.style.display = selectable ? "" : "none";
    clearBtn.style.display = selectable ? "" : "none";
    fullscreenBtn.style.marginLeft = selectable ? "" : "auto";
  }
  applySelectable();

  // ── Initial render ────────────────────────────────────────────────────────
  renderGrid();

  // ── Update handler ────────────────────────────────────────────────────────
  function handleUpdate(newProps) {
    onChangeRef = newProps.onChange;
    const disabledChanged = (newProps.disabled || false) !== isDisabled;
    isDisabled  = newProps.disabled || false;
    setDisabled(isDisabled);

    const newVal         = newProps.value || {};
    const newItems       = newVal.items             || [];
    const newSelected    = newVal.selected_indices   || [];
    const newColumns     = newVal.columns            || 3;
    const newLayout      = newVal.layout             || "grid";
    const newMultiSelect = (newVal.settings?.multi_select) !== false;
    const newSelectable  = (newVal.settings?.selectable) !== false;
    const newShowLabels  = newVal.show_labels !== false;
    const newLabelSize   = newVal.label_size  || 10;
    const newFlatten     = newVal.flatten !== false;
    const newCanFlatten  = newVal.settings?.can_flatten === true;

    let needsRender = false;

    if (JSON.stringify(newItems) !== JSON.stringify(items)) {
      items = newItems;
      needsRender = true;
    }
    if (JSON.stringify(newSelected) !== JSON.stringify(selectedIndices)) {
      selectedIndices = newSelected;
      needsRender = true;
    }
    if (newColumns !== columns) {
      columns = newColumns;
      colSlider.value   = columns;
      colVal.textContent = columns;
      needsRender = true;
    }
    if (newLayout !== layout) {
      layout = newLayout;
      gridBtn.classList.toggle("active",  layout === "grid");
      masonryBtn.classList.toggle("active", layout === "masonry");
      listBtn.classList.toggle("active", layout === "list");
      needsRender = true;
    }
    const multiSelectChanged = newMultiSelect !== multiSelect;
    if (multiSelectChanged) {
      multiSelect = newMultiSelect;
      // If switching to single-select with multiple items selected, clear down to none
      if (!multiSelect && selectedIndices.length > 1) {
        selectedIndices = [];
        needsRender = true;
      }
    }
    const selectableChanged = newSelectable !== selectable;
    if (selectableChanged) {
      selectable = newSelectable;
      applySelectable();
    }
    if (newShowLabels !== showLabels) {
      showLabels = newShowLabels;
      labelsBtn.classList.toggle("active", showLabels);
      wrapper.classList.toggle("sfg-hide-labels", !showLabels);
    }
    if (newFlatten !== flatten) {
      flatten = newFlatten;
      flattenBtn.classList.toggle("active", flatten);
    }
    if (newCanFlatten !== canFlatten) {
      canFlatten = newCanFlatten;
      flattenBtn.style.display = canFlatten ? "" : "none";
    }
    if (newLabelSize !== labelSize) {
      labelSize = newLabelSize;
      labelSizeSlider.value  = labelSize;
      labelSizeVal.textContent = labelSize;
      wrapper.style.setProperty("--sfg-label-size", labelSize + "px");
    }

    latestValue = newVal;
    if (needsRender) renderGrid();
    if (needsRender || disabledChanged || multiSelectChanged || selectableChanged) viewer.refresh();
  }

  // ── Cleanup ───────────────────────────────────────────────────────────────
  function cleanup() {
    gridRO.disconnect();
    cellObserver.disconnect();
    viewer.destroy();
    wrapper.remove();
    delete container._sfgInst;
  }

  container._sfgInst = { wrapper, handleUpdate, cleanup };
  return { cleanup, update: handleUpdate };
}
