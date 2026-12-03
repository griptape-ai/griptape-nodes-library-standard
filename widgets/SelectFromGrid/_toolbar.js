// _toolbar.js — Controls bar for the SelectFromGrid widget.
//
// Layout:
//   [Grid|Masonry|List]  [Columns ──●── N]  [☑ Labels] [Aa ──●── N]  · · ·  [N selected]  [Clear]  [⤢]
//
// createToolbar(opts) →
//   { controls, colSlider, colVal, gridBtn, masonryBtn, countEl, clearBtn,
//     labelsBtn, labelSizeSlider, labelSizeVal, fullscreenBtn, setDisabled }

import { mkIcon } from './_icons.js';

export function createToolbar({
  layout, columns, isDisabled,
  showLabels, labelSize,
  flatten, canFlatten,
  onColumnsChange, onColumnsCommit,
  onLayoutChange,
  onClear,
  onLabelsToggle,
  onFlattenToggle,
  onLabelSizeChange, onLabelSizeCommit,
  onCopy,
  onFullscreen,
}) {

  const controls = document.createElement("div");
  controls.className = "sfg-controls";

  // ── Column slider ──────────────────────────────────────────────────────────

  const colLabel = document.createElement("label");
  colLabel.className = "sfg-label sfg-col-label";
  colLabel.textContent = "Columns ";

  const colSlider = document.createElement("input");
  colSlider.type = "range";
  colSlider.className = "sfg-slider";
  colSlider.min = 1;
  colSlider.max = 8;
  colSlider.value = columns;
  colSlider.disabled = isDisabled;
  colLabel.appendChild(colSlider);

  const colVal = document.createElement("span");
  colVal.textContent = columns;
  colLabel.appendChild(colVal);

  // ── Layout toggle — segmented control ─────────────────────────────────────

  const layoutBtns = document.createElement("div");
  layoutBtns.className = "sfg-layout-btns";

  const gridBtn = document.createElement("button");
  gridBtn.type = "button";
  gridBtn.className = "sfg-layout-btn" + (layout === "grid" ? " active" : "");
  gridBtn.textContent = "Grid";
  gridBtn.disabled = isDisabled;

  const masonryBtn = document.createElement("button");
  masonryBtn.type = "button";
  masonryBtn.className = "sfg-layout-btn" + (layout === "masonry" ? " active" : "");
  masonryBtn.textContent = "Masonry";
  masonryBtn.disabled = isDisabled;

  const listBtn = document.createElement("button");
  listBtn.type = "button";
  listBtn.className = "sfg-layout-btn" + (layout === "list" ? " active" : "");
  listBtn.textContent = "List";
  listBtn.disabled = isDisabled;

  layoutBtns.appendChild(gridBtn);
  layoutBtns.appendChild(masonryBtn);
  layoutBtns.appendChild(listBtn);

  // ── Labels checkbox toggle ─────────────────────────────────────────────────

  const labelsBtn = document.createElement("button");
  labelsBtn.type = "button";
  labelsBtn.className = "sfg-labels-btn" + (showLabels !== false ? " active" : "");
  labelsBtn.disabled = isDisabled;

  const cbBox = document.createElement("span");
  cbBox.className = "sfg-cb-box";
  cbBox.appendChild(mkIcon("check", 9));
  labelsBtn.appendChild(cbBox);
  labelsBtn.appendChild(document.createTextNode("Labels"));

  // ── Flatten checkbox ───────────────────────────────────────────────────────
  // Only shown when the list holds nested lists. Disabled with the node, because the toggle
  // is saved in the grid value and a locked node rejects that update.

  const flattenBtn = document.createElement("button");
  flattenBtn.type = "button";
  flattenBtn.className = "sfg-labels-btn sfg-flatten-btn" + (flatten ? " active" : "");
  flattenBtn.title = "Show the items of nested lists as their own cells";
  flattenBtn.style.display = canFlatten ? "" : "none";
  flattenBtn.disabled = isDisabled;

  const flattenBox = document.createElement("span");
  flattenBox.className = "sfg-cb-box";
  flattenBox.appendChild(mkIcon("check", 9));
  flattenBtn.appendChild(flattenBox);
  flattenBtn.appendChild(document.createTextNode("Flatten"));

  // ── Label size slider ──────────────────────────────────────────────────────

  const labelSizeGroup = document.createElement("label");
  labelSizeGroup.className = "sfg-label sfg-label-size-group";
  labelSizeGroup.textContent = "Aa ";

  const labelSizeSlider = document.createElement("input");
  labelSizeSlider.type = "range";
  labelSizeSlider.className = "sfg-slider";
  labelSizeSlider.min = 8;
  labelSizeSlider.max = 32;
  labelSizeSlider.value = labelSize || 10;
  labelSizeSlider.disabled = isDisabled;
  labelSizeGroup.appendChild(labelSizeSlider);

  const labelSizeVal = document.createElement("span");
  labelSizeVal.textContent = labelSize || 10;
  labelSizeGroup.appendChild(labelSizeVal);

  // ── Selection count + clear ────────────────────────────────────────────────

  const countEl = document.createElement("span");
  countEl.className = "sfg-count";

  const clearBtn = document.createElement("button");
  clearBtn.type = "button";
  clearBtn.className = "sfg-clear-btn";
  clearBtn.textContent = "Clear";
  clearBtn.disabled = isDisabled;

  // ── Copy as text ───────────────────────────────────────────────────────────
  // Stays enabled while the node is disabled: copying doesn't change the value.

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "sfg-fullscreen-btn";
  copyBtn.title = "Copy as text";
  copyBtn.appendChild(mkIcon("copy", 12));

  // ── Fullscreen viewer ──────────────────────────────────────────────────────
  // Stays enabled while the node is disabled: browsing doesn't change the value.

  const fullscreenBtn = document.createElement("button");
  fullscreenBtn.type = "button";
  fullscreenBtn.className = "sfg-fullscreen-btn";
  fullscreenBtn.title = "Fullscreen";
  fullscreenBtn.appendChild(mkIcon("maximize-2", 12));

  // ── Assemble ───────────────────────────────────────────────────────────────

  // Layout buttons come first so they stay put when the column slider is hidden in List layout.
  controls.appendChild(layoutBtns);
  controls.appendChild(colLabel);
  controls.appendChild(labelsBtn);
  controls.appendChild(flattenBtn);
  controls.appendChild(labelSizeGroup);
  controls.appendChild(countEl);
  controls.appendChild(clearBtn);
  controls.appendChild(copyBtn);
  controls.appendChild(fullscreenBtn);

  // ── Wire events ────────────────────────────────────────────────────────────

  colSlider.addEventListener("pointerdown", (e) => e.stopPropagation());
  colSlider.addEventListener("input", () => {
    colVal.textContent = colSlider.value;
    onColumnsChange(parseInt(colSlider.value, 10));
  });
  colSlider.addEventListener("change", () => {
    if (onColumnsCommit) onColumnsCommit(parseInt(colSlider.value, 10));
  });

  gridBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  gridBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    gridBtn.classList.add("active");
    masonryBtn.classList.remove("active");
    listBtn.classList.remove("active");
    onLayoutChange("grid");
  });

  masonryBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  masonryBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    masonryBtn.classList.add("active");
    gridBtn.classList.remove("active");
    listBtn.classList.remove("active");
    onLayoutChange("masonry");
  });

  listBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  listBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    listBtn.classList.add("active");
    gridBtn.classList.remove("active");
    masonryBtn.classList.remove("active");
    onLayoutChange("list");
  });

  clearBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  clearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    onClear();
  });

  copyBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  copyBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    onCopy(copyBtn);
  });

  fullscreenBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  fullscreenBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    onFullscreen();
  });

  labelsBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  labelsBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    labelsBtn.classList.toggle("active");
    if (onLabelsToggle) onLabelsToggle(labelsBtn.classList.contains("active"));
  });

  flattenBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  flattenBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    flattenBtn.classList.toggle("active");
    if (onFlattenToggle) onFlattenToggle(flattenBtn.classList.contains("active"));
  });

  labelSizeSlider.addEventListener("pointerdown", (e) => e.stopPropagation());
  labelSizeSlider.addEventListener("input", () => {
    const n = parseInt(labelSizeSlider.value, 10);
    labelSizeVal.textContent = n;
    if (onLabelSizeChange) onLabelSizeChange(n);
  });
  labelSizeSlider.addEventListener("change", () => {
    if (onLabelSizeCommit) onLabelSizeCommit(parseInt(labelSizeSlider.value, 10));
  });

  // ── Toolbar API ────────────────────────────────────────────────────────────

  function setDisabled(disabled) {
    colSlider.disabled      = disabled;
    gridBtn.disabled        = disabled;
    masonryBtn.disabled     = disabled;
    listBtn.disabled        = disabled;
    clearBtn.disabled       = disabled;
    labelsBtn.disabled      = disabled;
    flattenBtn.disabled     = disabled;
    labelSizeSlider.disabled = disabled;
  }

  return {
    controls, colSlider, colVal,
    gridBtn, masonryBtn, listBtn,
    countEl, clearBtn,
    labelsBtn, flattenBtn, labelSizeSlider, labelSizeVal,
    copyBtn, fullscreenBtn,
    setDisabled,
  };
}
