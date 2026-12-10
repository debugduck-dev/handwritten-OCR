/* InkMath — Interactive Drawing Canvas, Stage 2 2D LaTeX Transformer + Stage 1.8 CNN Studio */

const state = {
  engine: "stage2",      // "stage2" | "stage1"
  stage2Loaded: false,
  stage1Loaded: false,
  classes: [],
  strokes: [],           // Array of { width, points: [{x, y}] }
  currentStroke: null,
  drawing: false,
  uploadedFile: null,    // File object when user uploads a photo
  uploadedImg: null,     // HTMLImageElement preview when photo uploaded
  photoCrop: null,       // Normalized { x, y, w, h } in 0..1 on uploaded photo
  cropDrag: null,        // Active drag rect { x0, y0, x1, y1 } in canvas CSS coords
  lastResult: null,      // Latest /api/recognize or /api/recognize-2d payload
  editedTokens: [],      // Stage 1.8: Array of { class_name, line_index, is_superscript }
  savedCount: 0,
  s2SavedCount: 0,
  busy: false,
};

// DOM refs
const drawCanvas = document.getElementById("draw-canvas");
const overlayCanvas = document.getElementById("overlay-canvas");
const drawCtx = drawCanvas.getContext("2d");
const overlayCtx = overlayCanvas.getContext("2d");
const canvasStage = document.getElementById("canvas-stage");
const placeholder = document.getElementById("canvas-placeholder");
const placeholderMain = document.getElementById("placeholder-main");
const placeholderSub = document.getElementById("placeholder-sub");
const photoBanner = document.getElementById("photo-banner");
const brandStage = document.getElementById("brand-stage");

const engStage2Btn = document.getElementById("eng-stage2");
const engStage1Btn = document.getElementById("eng-stage1");
const boxesControl = document.getElementById("boxes-control");

const btnUndo = document.getElementById("btn-undo");
const btnClear = document.getElementById("btn-clear");
const btnUpload = document.getElementById("btn-upload");
const btnResetCrop = document.getElementById("btn-reset-crop");
const btnClearPhoto = document.getElementById("btn-clear-photo");
const btnRecognize = document.getElementById("btn-recognize");
const btnSaveFeedback = document.getElementById("btn-save-feedback");
const btnFinetune = document.getElementById("btn-finetune");
const btnFinetuneLab = document.getElementById("btn-finetune-lab");
const photoInput = document.getElementById("photo-input");
const penWidthInput = document.getElementById("pen-width");
const penWidthVal = document.getElementById("pen-width-val");
const toggleBoxes = document.getElementById("toggle-boxes");

const exprLabel = document.getElementById("expr-label");
const exprDisplay = document.getElementById("expr-display");
const answerLabel = document.getElementById("answer-label");
const answerDisplay = document.getElementById("answer-display");
const decimalBadge = document.getElementById("decimal-badge");
const inferenceMeta = document.getElementById("inference-meta");
const noticeStrip = document.getElementById("notice-strip");

const latexEditBar = document.getElementById("latex-edit-bar");
const latexEditInput = document.getElementById("latex-edit-input");
const btnCopyLatex = document.getElementById("btn-copy-latex");

const stage2Inspector = document.getElementById("stage2-inspector");
const stage2PreviewImg = document.getElementById("stage2-preview-img");
const stage2PreviewEmpty = document.getElementById("stage2-preview-empty");
const stage2SeqMeta = document.getElementById("stage2-seq-meta");
const stage2TokenStrip = document.getElementById("stage2-token-strip");
const btnS2SaveFeedback = document.getElementById("btn-s2-save-feedback");
const btnS2Finetune = document.getElementById("btn-s2-finetune");
const btnS2FinetuneLab = document.getElementById("btn-s2-finetune-lab");

const inspectorSection = document.getElementById("inspector-section");
const symbolGrid = document.getElementById("symbol-grid");
const toastEl = document.getElementById("toast");

let toastTimer = null;
function showToast(msg, duration = 3200) {
  toastEl.textContent = msg;
  toastEl.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toastEl.hidden = true;
  }, duration);
}

// ---------------------------------------------------------------------------
// KaTeX Rendering (with clean plain-text fallback)
// ---------------------------------------------------------------------------

function renderMathInto(el, latexStr, fallbackText = "—", displayMode = false) {
  const txt = (latexStr || "").trim();
  if (!txt) {
    el.textContent = fallbackText;
    return;
  }
  if (window.katex && typeof window.katex.render === "function") {
    try {
      window.katex.render(txt, el, {
        throwOnError: false,
        displayMode,
        strict: false,
      });
      return;
    } catch {
      // Fall through to plain text
    }
  }
  el.textContent = fallbackText || txt;
}

// ---------------------------------------------------------------------------
// Engine Switcher (Stage 2 2D Transformer vs Stage 1.8 Symbol CNN)
// ---------------------------------------------------------------------------

function setEngine(engine, autoRun = true) {
  state.engine = engine;
  const isS2 = engine === "stage2";

  engStage2Btn.classList.toggle("active", isS2);
  engStage1Btn.classList.toggle("active", !isS2);
  brandStage.textContent = isS2 ? "Stage 3 · Calculus & 2D LaTeX" : "Stage 1.8 · Symbol CNN";

  boxesControl.hidden = isS2;
  stage2Inspector.hidden = !isS2;
  inspectorSection.hidden = isS2;
  exprLabel.textContent = isS2 ? "Recognized LaTeX" : "Recognized Expression";

  if (isS2) {
    placeholderMain.innerHTML =
      'Draw a 2D equation or integral — try <span class="mono">∫ sin x dx</span>, a stacked fraction, or <span class="mono">√(x + 4) = 3</span>';
    placeholderSub.innerHTML =
      'End-to-end 2D LaTeX Transformer supports <span class="mono">\\int</span>, <span class="mono">\\sin \\cos \\tan \\ln</span>, <span class="mono">\\frac</span>, <span class="mono">\\sqrt</span>, <span class="mono">x² π ∞</span> &amp; drag-to-crop photos.';
  } else {
    placeholderMain.innerHTML =
      'Draw an equation here — try <span class="mono">14 + 28</span>, <span class="mono">18 ÷ 3</span>, or <span class="mono">2x + 5 = 13</span>';
    placeholderSub.innerHTML =
      'Supported symbols: <span class="mono">0–9  +  -  ×  ÷  (  )  =  x  y</span> &nbsp;·&nbsp; Supports exponents (<span class="mono">x²</span>), multi-line steps, or photo uploads.';
  }

  updateTopStatusPill();
  resetResultUI();
  drawOverlayBoxes();

  if (autoRun && (state.strokes.length > 0 || state.uploadedFile)) {
    runRecognition();
  }
}

engStage2Btn.addEventListener("click", () => setEngine("stage2"));
engStage1Btn.addEventListener("click", () => setEngine("stage1"));

// ---------------------------------------------------------------------------
// Canvas Sizing & Smooth Drawing
// ---------------------------------------------------------------------------

function resizeCanvases() {
  const rect = canvasStage.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(300, Math.round(rect.width));
  const h = Math.max(200, Math.round(rect.height));

  for (const c of [drawCanvas, overlayCanvas]) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  drawCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

  redrawStrokes();
  if (state.lastResult || state.cropDrag || state.photoCrop) drawOverlayBoxes();
}

function getPhotoDrawBounds() {
  if (!state.uploadedImg) return null;
  const rect = canvasStage.getBoundingClientRect();
  const img = state.uploadedImg;
  const scale = Math.min(rect.width / img.width, rect.height / img.height);
  const dw = img.width * scale;
  const dh = img.height * scale;
  const ox = (rect.width - dw) / 2;
  const oy = (rect.height - dh) / 2;
  return { ox, oy, dw, dh };
}

function redrawStrokes() {
  const rect = canvasStage.getBoundingClientRect();
  drawCtx.clearRect(0, 0, rect.width, rect.height);

  if (state.uploadedImg) {
    const b = getPhotoDrawBounds();
    drawCtx.drawImage(state.uploadedImg, b.ox, b.oy, b.dw, b.dh);
    placeholder.classList.add("hidden");
    btnUndo.disabled = true;
    return;
  }

  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.strokeStyle = "#18181b";
  drawCtx.fillStyle = "#18181b";

  for (const stroke of state.strokes) {
    const pts = stroke.points;
    if (pts.length === 0) continue;
    if (pts.length === 1) {
      drawCtx.beginPath();
      drawCtx.arc(pts[0].x, pts[0].y, stroke.width / 2, 0, Math.PI * 2);
      drawCtx.fill();
      continue;
    }
    drawCtx.lineWidth = stroke.width;
    drawCtx.beginPath();
    drawCtx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length - 1; i++) {
      const mx = (pts[i].x + pts[i + 1].x) / 2;
      const my = (pts[i].y + pts[i + 1].y) / 2;
      drawCtx.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
    }
    const last = pts[pts.length - 1];
    drawCtx.lineTo(last.x, last.y);
    drawCtx.stroke();
  }

  const hasContent = state.strokes.length > 0;
  placeholder.classList.toggle("hidden", hasContent);
  btnUndo.disabled = !hasContent;
}

function getPointerPos(evt) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: evt.clientX - rect.left,
    y: evt.clientY - rect.top,
  };
}

drawCanvas.addEventListener("pointerdown", (e) => {
  const pt = getPointerPos(e);
  if (state.uploadedImg) {
    const b = getPhotoDrawBounds();
    const cx = Math.max(b.ox, Math.min(b.ox + b.dw, pt.x));
    const cy = Math.max(b.oy, Math.min(b.oy + b.dh, pt.y));
    drawCanvas.setPointerCapture(e.pointerId);
    state.cropDrag = { x0: cx, y0: cy, x1: cx, y1: cy };
    drawOverlayBoxes();
    return;
  }
  drawCanvas.setPointerCapture(e.pointerId);
  state.drawing = true;
  state.currentStroke = {
    width: Number(penWidthInput.value),
    points: [pt],
  };
  state.strokes.push(state.currentStroke);
  clearOverlay();
  redrawStrokes();
});

drawCanvas.addEventListener("pointermove", (e) => {
  if (state.cropDrag && state.uploadedImg) {
    const pt = getPointerPos(e);
    const b = getPhotoDrawBounds();
    state.cropDrag.x1 = Math.max(b.ox, Math.min(b.ox + b.dw, pt.x));
    state.cropDrag.y1 = Math.max(b.oy, Math.min(b.oy + b.dh, pt.y));
    drawOverlayBoxes();
    return;
  }
  if (!state.drawing || !state.currentStroke) return;
  const pt = getPointerPos(e);
  const pts = state.currentStroke.points;
  const prev = pts[pts.length - 1];
  if (Math.hypot(pt.x - prev.x, pt.y - prev.y) >= 1.5) {
    pts.push(pt);
    redrawStrokes();
  }
});

function finishStroke() {
  if (state.cropDrag && state.uploadedImg) {
    const drag = state.cropDrag;
    state.cropDrag = null;
    const b = getPhotoDrawBounds();
    const rx0 = Math.min(drag.x0, drag.x1);
    const ry0 = Math.min(drag.y0, drag.y1);
    const rw = Math.abs(drag.x1 - drag.x0);
    const rh = Math.abs(drag.y1 - drag.y0);
    if (rw >= 14 && rh >= 14) {
      state.photoCrop = {
        x: (rx0 - b.ox) / b.dw,
        y: (ry0 - b.oy) / b.dh,
        w: rw / b.dw,
        h: rh / b.dh,
      };
      btnResetCrop.hidden = false;
      drawOverlayBoxes();
      runRecognition();
    } else {
      drawOverlayBoxes();
    }
    return;
  }
  state.drawing = false;
  state.currentStroke = null;
}

drawCanvas.addEventListener("pointerup", finishStroke);
drawCanvas.addEventListener("pointercancel", finishStroke);

penWidthInput.addEventListener("input", () => {
  penWidthVal.textContent = `${penWidthInput.value}px`;
});

toggleBoxes.addEventListener("change", () => {
  drawOverlayBoxes();
});

btnUndo.addEventListener("click", () => {
  if (state.strokes.length === 0) return;
  state.strokes.pop();
  clearOverlay();
  redrawStrokes();
});

function clearAll() {
  state.strokes = [];
  state.uploadedFile = null;
  state.uploadedImg = null;
  state.photoCrop = null;
  state.cropDrag = null;
  state.lastResult = null;
  state.editedTokens = [];
  photoBanner.hidden = true;
  btnResetCrop.hidden = true;
  photoInput.value = "";
  clearOverlay();
  redrawStrokes();
  resetResultUI();
}

btnClear.addEventListener("click", clearAll);
btnClearPhoto.addEventListener("click", clearAll);
btnResetCrop.addEventListener("click", () => {
  state.photoCrop = null;
  btnResetCrop.hidden = true;
  drawOverlayBoxes();
  runRecognition();
});

btnUpload.addEventListener("click", () => photoInput.click());
photoInput.addEventListener("change", () => {
  const file = photoInput.files?.[0];
  if (!file) return;
  state.strokes = [];
  state.uploadedFile = file;
  state.photoCrop = null;
  state.cropDrag = null;
  btnResetCrop.hidden = true;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    state.uploadedImg = img;
    photoBanner.hidden = false;
    clearOverlay();
    redrawStrokes();
    runRecognition();
  };
  img.src = url;
});

function clearOverlay() {
  const rect = canvasStage.getBoundingClientRect();
  overlayCtx.clearRect(0, 0, rect.width, rect.height);
}

function drawOverlayBoxes() {
  clearOverlay();
  const rect = canvasStage.getBoundingClientRect();

  if (state.uploadedImg) {
    const b = getPhotoDrawBounds();
    let box = null;
    if (state.cropDrag) {
      box = {
        x: Math.min(state.cropDrag.x0, state.cropDrag.x1),
        y: Math.min(state.cropDrag.y0, state.cropDrag.y1),
        w: Math.abs(state.cropDrag.x1 - state.cropDrag.x0),
        h: Math.abs(state.cropDrag.y1 - state.cropDrag.y0),
      };
    } else if (state.photoCrop) {
      box = {
        x: b.ox + state.photoCrop.x * b.dw,
        y: b.oy + state.photoCrop.y * b.dh,
        w: state.photoCrop.w * b.dw,
        h: state.photoCrop.h * b.dh,
      };
    }
    if (box && box.w > 2 && box.h > 2) {
      overlayCtx.save();
      overlayCtx.fillStyle = "rgba(24, 24, 27, 0.36)";
      overlayCtx.beginPath();
      overlayCtx.rect(b.ox, b.oy, b.dw, b.dh);
      overlayCtx.rect(box.x, box.y, box.w, box.h);
      overlayCtx.fill("evenodd");
      overlayCtx.strokeStyle = "#1d4ed8";
      overlayCtx.lineWidth = 2;
      overlayCtx.setLineDash([6, 4]);
      overlayCtx.strokeRect(box.x, box.y, box.w, box.h);
      overlayCtx.restore();
    }
  }

  if (state.engine !== "stage1") return;
  if (!toggleBoxes.checked || !state.lastResult || !state.lastResult.symbols?.length) return;

  const [imgW, imgH] = state.lastResult.image_size;
  if (!imgW || !imgH) return;

  let scaleX, scaleY, offX = 0, offY = 0;
  if (state.uploadedImg) {
    const b = getPhotoDrawBounds();
    const [fullW, fullH] = state.lastResult.full_image_size || [imgW, imgH];
    const [cropX, cropY] = state.lastResult.crop_rect_px || [0, 0, fullW, fullH];
    scaleX = b.dw / fullW;
    scaleY = b.dh / fullH;
    offX = b.ox + cropX * scaleX;
    offY = b.oy + cropY * scaleY;
  } else {
    scaleX = rect.width / imgW;
    scaleY = rect.height / imgH;
  }

  overlayCtx.font = '600 12px "IBM Plex Mono", monospace';
  state.lastResult.symbols.forEach((sym, i) => {
    const [bx, by, bw, bh] = sym.bbox;
    const x = offX + bx * scaleX;
    const y = offY + by * scaleY;
    const w = bw * scaleX;
    const h = bh * scaleY;

    const tok = state.editedTokens[i];
    const activeCls = tok ? tok.class_name : sym.resolved_class;
    const display = classDisplay(activeCls) + (tok?.is_superscript ? "²" : "");
    const lowConf = sym.confidence < 0.72;
    const strokeColor = lowConf ? "#b45309" : "#1d4ed8";

    overlayCtx.strokeStyle = strokeColor;
    overlayCtx.lineWidth = 1.5;
    overlayCtx.strokeRect(x - 3, y - 3, w + 6, h + 6);

    const tag = `${display} ${Math.round(sym.confidence * 100)}%`;
    const tw = overlayCtx.measureText(tag).width + 10;
    const ty = Math.max(18, y - 6);
    overlayCtx.fillStyle = strokeColor;
    overlayCtx.fillRect(x - 3, ty - 15, tw, 17);
    overlayCtx.fillStyle = "#ffffff";
    overlayCtx.fillText(tag, x + 2, ty - 2);
  });
}

// ---------------------------------------------------------------------------
// API Calls & Rendering (Stage 2 + Stage 1.8)
// ---------------------------------------------------------------------------

function classDisplay(clsName) {
  const found = state.classes.find((c) => c.name === clsName);
  return found ? found.display : clsName;
}

// Bumped whenever the result panel is reset or a new request replaces the one in flight, so a
// late response from an older request never paints over newer content.
let resultGeneration = 0;

function resetResultUI() {
  resultGeneration += 1;
  exprDisplay.textContent = "—";
  answerLabel.textContent = "SymPy Result";
  answerDisplay.textContent = "—";
  answerDisplay.classList.remove("is-error");
  decimalBadge.hidden = true;
  inferenceMeta.textContent = "";
  noticeStrip.hidden = true;
  latexEditBar.hidden = true;
  latexEditInput.value = "";
  btnSaveFeedback.disabled = true;
  btnS2SaveFeedback.disabled = true;

  stage2PreviewImg.hidden = true;
  stage2PreviewImg.src = "";
  stage2PreviewEmpty.hidden = false;
  stage2SeqMeta.textContent = "Waiting for recognition…";
  stage2TokenStrip.innerHTML = "";

  symbolGrid.innerHTML =
    '<div class="empty-inspector">Draw an expression and press <strong>Recognize &amp; Solve</strong> (or <kbd>Enter</kbd>) to inspect every segmented crop, CNN confidence score, and correction control.</div>';
}

function renderSolveOutput(data, inferenceMs = null, useLatex = false) {
  if (useLatex) {
    renderMathInto(exprDisplay, data.latex, data.latex || "—", false);
  } else {
    exprDisplay.textContent = data.display_expression || "—";
  }

  const labelMap = {
    evaluation: "Evaluated Answer",
    integral: "Evaluated Integral",
    equation: "Solved Equation",
    identity: "Equality Check",
    simplified: "Simplified Expression",
    factored: "Factored Form",
    derivation: "Multi-Line Check",
    error: "Parse Notice",
    empty: "SymPy Result",
  };
  answerLabel.textContent = labelMap[data.kind] || "SymPy Result";

  if (data.error) {
    answerDisplay.textContent = data.error;
    answerDisplay.classList.add("is-error");
    decimalBadge.hidden = true;
  } else {
    answerDisplay.classList.remove("is-error");
    if (useLatex && data.result_latex) {
      renderMathInto(answerDisplay, data.result_latex, data.result_text || "—", false);
    } else {
      answerDisplay.textContent = data.result_text || "—";
    }
    if (data.decimal_value) {
      decimalBadge.textContent = `≈ ${data.decimal_value}`;
      decimalBadge.hidden = false;
    } else {
      decimalBadge.hidden = true;
    }
  }

  if (inferenceMs !== null) {
    if (useLatex) {
      const nTok = data.tokens ? data.tokens.length : 0;
      const confPct = data.avg_confidence ? ` · ${Math.round(data.avg_confidence * 100)}% avg` : "";
      inferenceMeta.textContent = `${nTok} token${nTok === 1 ? "" : "s"}${confPct} · ${inferenceMs} ms`;
    } else {
      const nSym = data.symbols ? data.symbols.length : state.editedTokens.length;
      inferenceMeta.textContent = `${nSym} symbol${nSym === 1 ? "" : "s"} · ${inferenceMs} ms`;
    }
  }

  if (data.notes && data.notes.length > 0) {
    noticeStrip.className = "notice-strip";
    noticeStrip.textContent = data.notes.join("  ");
    noticeStrip.hidden = false;
  } else {
    noticeStrip.hidden = true;
  }
}

function renderStage2Inspector(data) {
  if (data.normalized_2d_b64) {
    stage2PreviewImg.src = data.normalized_2d_b64;
    stage2PreviewImg.hidden = false;
    stage2PreviewEmpty.hidden = true;
    btnS2SaveFeedback.disabled = false;
  } else {
    stage2PreviewImg.hidden = true;
    stage2PreviewEmpty.hidden = false;
    btnS2SaveFeedback.disabled = true;
  }

  const tokens = data.tokens || [];
  stage2SeqMeta.textContent = tokens.length
    ? `${tokens.length} LaTeX tokens · beam width = 4`
    : "No ink tokens generated";

  stage2TokenStrip.innerHTML = "";
  tokens.forEach((tokItem, idx) => {
    const card = document.createElement("div");
    card.className = "token-card";
    if (tokItem.confidence < 0.75) card.classList.add("is-low-conf");

    const pct = Math.round(tokItem.confidence * 100);
    const head = document.createElement("div");
    head.className = "token-card-head mono";
    head.innerHTML = `<span class="token-step">t=${idx + 1}</span><span class="token-conf">${pct}%</span>`;

    const val = document.createElement("div");
    val.className = "token-val mono";
    val.textContent = tokItem.token;

    const topk = document.createElement("div");
    topk.className = "topk-list";
    (tokItem.top_k || []).forEach((cand) => {
      const row = document.createElement("div");
      row.className = "topk-row mono";
      const cpct = Math.round(cand.confidence * 100);
      row.innerHTML = `
        <span class="topk-sym" title="${cand.token}">${cand.token.replace("\\", "")}</span>
        <div class="topk-track"><div class="topk-fill" style="width:${cpct}%"></div></div>
        <span class="topk-pct">${cpct}%</span>
      `;
      topk.appendChild(row);
    });

    card.appendChild(head);
    card.appendChild(val);
    card.appendChild(topk);
    stage2TokenStrip.appendChild(card);
  });
}

function renderSymbolTiles(symbols) {
  if (!symbols || symbols.length === 0) {
    symbolGrid.innerHTML =
      '<div class="empty-inspector">No ink strokes detected. Draw clearly inside the graph paper pad and try again.</div>';
    btnSaveFeedback.disabled = true;
    return;
  }

  btnSaveFeedback.disabled = false;
  symbolGrid.innerHTML = "";

  const multiLine = symbols.some((s) => (s.line_index || 0) > 0);
  symbols.forEach((sym, i) => {
    const tile = document.createElement("div");
    tile.className = "symbol-tile";
    if (sym.confidence < 0.72) tile.classList.add("is-low-conf");

    const top = document.createElement("div");
    top.className = "tile-top";

    const img = document.createElement("img");
    img.className = "tile-crop";
    img.src = sym.crop_32_b64;
    img.alt = `Normalized 32 by 32 tensor for symbol ${i + 1}`;

    const head = document.createElement("div");
    head.className = "tile-head";

    const idxRow = document.createElement("div");
    idxRow.className = "tile-idx-row";

    const idxLabel = document.createElement("div");
    idxLabel.className = "tile-idx mono";
    idxLabel.textContent = multiLine ? `L${sym.line_index + 1} #${i + 1}` : `Symbol #${i + 1}`;

    const supBtn = document.createElement("button");
    supBtn.type = "button";
    supBtn.className = "sup-toggle" + (state.editedTokens[i]?.is_superscript ? " active" : "");
    supBtn.title = "Toggle superscript exponent";
    supBtn.textContent = "x²";
    supBtn.addEventListener("click", async () => {
      const tok = state.editedTokens[i];
      if (!tok) return;
      tok.is_superscript = !tok.is_superscript;
      supBtn.classList.toggle("active", tok.is_superscript);
      drawOverlayBoxes();
      await reSolveFromEdits();
    });

    idxRow.appendChild(idxLabel);
    idxRow.appendChild(supBtn);

    const select = document.createElement("select");
    select.className = "tile-select";
    select.setAttribute("aria-label", `Correct label for symbol ${i + 1}`);
    state.classes.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.name;
      opt.textContent = `${c.display}  (${c.name})`;
      if (c.name === state.editedTokens[i]?.class_name) opt.selected = true;
      select.appendChild(opt);
    });

    select.addEventListener("change", async () => {
      state.editedTokens[i].class_name = select.value;
      tile.classList.toggle("is-edited", select.value !== sym.predicted_class);
      drawOverlayBoxes();
      await reSolveFromEdits();
    });

    head.appendChild(idxRow);
    head.appendChild(select);
    top.appendChild(img);
    top.appendChild(head);

    const topk = document.createElement("div");
    topk.className = "topk-list";
    sym.top_k.forEach((cand) => {
      const row = document.createElement("div");
      row.className = "topk-row mono";
      const pct = Math.round(cand.confidence * 100);
      row.innerHTML = `
        <span class="topk-sym">${cand.display}</span>
        <div class="topk-track"><div class="topk-fill" style="width:${pct}%"></div></div>
        <span class="topk-pct">${pct}%</span>
      `;
      topk.appendChild(row);
    });

    tile.appendChild(top);
    tile.appendChild(topk);
    symbolGrid.appendChild(tile);
  });
}

async function runRecognition() {
  if (state.busy) return;
  if (!state.uploadedFile && state.strokes.length === 0) {
    showToast("Draw an equation or upload a photo first.");
    return;
  }

  state.busy = true;
  btnRecognize.disabled = true;
  btnRecognize.textContent = "Recognizing…";
  const generation = ++resultGeneration;

  try {
    const form = new FormData();
    if (state.uploadedFile) {
      form.append("file", state.uploadedFile);
      form.append("source_mode", "photo");
      if (state.photoCrop) {
        form.append("crop_x", String(state.photoCrop.x));
        form.append("crop_y", String(state.photoCrop.y));
        form.append("crop_w", String(state.photoCrop.w));
        form.append("crop_h", String(state.photoCrop.h));
      }
    } else {
      const blob = await new Promise((resolve) => drawCanvas.toBlob(resolve, "image/png"));
      form.append("file", blob, "canvas.png");
      form.append("source_mode", "canvas");
    }

    const endpoint = state.engine === "stage2" ? "/api/recognize-2d" : "/api/recognize";
    const res = await fetch(endpoint, { method: "POST", body: form });
    const data = await readJson(res);
    if (generation !== resultGeneration) return; // cleared or switched engine while waiting
    if (!res.ok) {
      throw new Error(errorDetail(data, `Recognition failed (HTTP ${res.status}).`));
    }

    state.lastResult = data;
    if (state.engine === "stage2") {
      latexEditBar.hidden = false;
      latexEditInput.value = data.latex || "";
      renderSolveOutput(data, data.inference_ms, true);
      renderStage2Inspector(data);
      clearOverlay();
      drawOverlayBoxes();
    } else {
      latexEditBar.hidden = true;
      state.editedTokens = (data.symbols || []).map((s) => ({
        class_name: s.resolved_class,
        line_index: s.line_index || 0,
        is_superscript: Boolean(s.is_superscript),
      }));
      renderSolveOutput(data, data.inference_ms, false);
      renderSymbolTiles(data.symbols);
      drawOverlayBoxes();
    }
  } catch (err) {
    if (generation === resultGeneration) {
      noticeStrip.className = "notice-strip is-error";
      noticeStrip.textContent = err.message;
      noticeStrip.hidden = false;
    }
  } finally {
    state.busy = false;
    btnRecognize.disabled = false;
    btnRecognize.innerHTML =
      '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg> Recognize &amp; Solve';
  }
}

// Parse a JSON response body, tolerating empty or non-JSON bodies (e.g. a proxy error page).
async function readJson(res) {
  try {
    return await res.json();
  } catch {
    return {};
  }
}

// FastAPI's `detail` is a string for HTTP errors but a list of {msg, ...} for validation errors.
function errorDetail(data, fallback) {
  const d = data && data.detail;
  if (Array.isArray(d)) return d.map((e) => (e && e.msg) || String(e)).join("; ") || fallback;
  return (typeof d === "string" && d) || fallback;
}

// Replace the answer with an error, so a failed re-solve never leaves a stale result on screen.
function showSolveError(message) {
  answerLabel.textContent = "Parse Notice";
  answerDisplay.textContent = message;
  answerDisplay.classList.add("is-error");
  decimalBadge.hidden = true;
}

let latexEditTimer = null;
latexEditInput.addEventListener("input", () => {
  const val = latexEditInput.value;
  renderMathInto(exprDisplay, val, val || "—", false);
  clearTimeout(latexEditTimer);
  latexEditTimer = setTimeout(async () => {
    try {
      const res = await fetch("/api/solve-latex", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ latex: val }),
      });
      const data = await readJson(res);
      if (val !== latexEditInput.value) return; // a newer edit is already on its way
      if (res.ok) {
        renderSolveOutput(
          { ...data, tokens: state.lastResult?.tokens, avg_confidence: state.lastResult?.avg_confidence },
          state.lastResult?.inference_ms ?? null,
          true
        );
      } else {
        showSolveError(errorDetail(data, `Could not re-solve the edited LaTeX (HTTP ${res.status}).`));
      }
    } catch {
      if (val === latexEditInput.value) showSolveError("Network error: the result may be out of date.");
    }
  }, 240);
});

btnCopyLatex.addEventListener("click", async () => {
  const txt = latexEditInput.value.trim();
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    showToast("Copied LaTeX to clipboard!");
  } catch {
    showToast(txt);
  }
});

async function reSolveFromEdits() {
  if (!state.editedTokens.length) return;
  const generation = ++resultGeneration;
  try {
    const res = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tokens: state.editedTokens }),
    });
    const data = await readJson(res);
    if (generation !== resultGeneration) return; // a newer edit, Clear or engine switch came first
    if (res.ok) {
      renderSolveOutput(data, state.lastResult?.inference_ms ?? null, false);
    } else {
      showSolveError(errorDetail(data, `Could not re-solve the edited symbols (HTTP ${res.status}).`));
    }
  } catch {
    if (generation === resultGeneration) showSolveError("Network error: the result may be out of date.");
  }
}

btnRecognize.addEventListener("click", runRecognition);

btnSaveFeedback.addEventListener("click", async () => {
  if (!state.lastResult?.symbols?.length) return;
  const samples = state.lastResult.symbols.map((sym, i) => ({
    crop_b64: sym.crop_32_b64,
    label: state.editedTokens[i]?.class_name || sym.resolved_class,
  }));

  btnSaveFeedback.disabled = true;
  try {
    // The server caps samples per request (MAX_FEEDBACK_SAMPLES), so send long results in batches.
    const BATCH = 128;
    let saved = 0;
    let total = null;
    for (let start = 0; start < samples.length; start += BATCH) {
      const res = await trainingFetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ samples: samples.slice(start, start + BATCH) }),
      });
      const data = await readJson(res);
      if (!res.ok) {
        const prefix = saved ? `Saved ${saved} symbols, then: ` : "";
        throw new Error(prefix + errorDetail(data, "Failed to save samples."));
      }
      saved += data.saved;
      total = data.user_sample_total;
    }
    updateSavedCount(total);
    showToast(`Saved ${saved} symbol${saved === 1 ? "" : "s"} to your handwriting dataset!`);
    await loadModelInfo();
  } catch (err) {
    showToast(err.message);
  } finally {
    btnSaveFeedback.disabled = false;
  }
});

async function runFinetune() {
  if (state.busy) return;
  state.busy = true;
  btnFinetune.disabled = true;
  btnFinetuneLab.disabled = true;
  showToast("Fine-tuning MathSymbolCNN on your handwriting…", 6000);

  try {
    const res = await trainingFetch("/api/finetune", { method: "POST" });
    const data = await readJson(res);
    if (!res.ok) throw new Error(errorDetail(data, "Fine-tuning failed."));

    const s = data.stats;
    const msg = s.accepted === false
      ? `Fine-tune not applied: ${s.reason} The previous weights are still in use.`
      : `Fine-tuned in ${s.seconds}s on ${s.user_samples} saved symbols! ` +
        `Your handwriting acc: ${(s.user_acc_before * 100).toFixed(1)}% → ${(s.user_acc_after * 100).toFixed(1)}% · ` +
        `Val acc: ${(s.val_acc_after * 100).toFixed(2)}%`;

    const labReport = document.getElementById("finetune-report");
    labReport.className = s.accepted === false ? "notice-strip is-error" : "notice-strip is-success";
    labReport.textContent = msg;
    labReport.hidden = false;

    showToast(msg, 5500);
    await loadModelInfo();
    if (state.strokes.length > 0 || state.uploadedFile) {
      await runRecognition();
    }
  } catch (err) {
    showToast(err.message, 4500);
  } finally {
    state.busy = false;
    updateSavedCount(state.savedCount);
  }
}

btnFinetune.addEventListener("click", runFinetune);
btnFinetuneLab.addEventListener("click", runFinetune);

// Training routes (save samples / fine-tune) may need an admin token when the server sets
// INKMATH_ADMIN_TOKEN. The token is asked for once, kept in memory, and remembered in this
// browser's localStorage when the browser allows it (it throws when site data is blocked).
const ADMIN_TOKEN_KEY = "inkmathAdminToken";
// HTTP header values must be printable ASCII; anything else makes fetch() throw before sending.
const PRINTABLE_ASCII = /^[\x20-\x7E]+$/;
let adminToken = null;
let adminTokenLoaded = false;

function setAdminToken(token) {
  adminToken = token || null;
  adminTokenLoaded = true;
  try {
    if (adminToken) localStorage.setItem(ADMIN_TOKEN_KEY, adminToken);
    else localStorage.removeItem(ADMIN_TOKEN_KEY);
  } catch {
    // storage is blocked: the token lasts until the page is closed
  }
}

function currentAdminToken() {
  if (!adminTokenLoaded) {
    adminTokenLoaded = true;
    try {
      adminToken = localStorage.getItem(ADMIN_TOKEN_KEY);
    } catch {
      adminToken = null;
    }
    if (adminToken && !PRINTABLE_ASCII.test(adminToken)) setAdminToken(null); // unusable; ask again on a 401
  }
  return adminToken;
}

async function trainingFetch(url, options = {}) {
  const send = () => {
    const headers = { ...(options.headers || {}) };
    const token = currentAdminToken();
    if (token) headers["X-Admin-Token"] = token;
    return fetch(url, { ...options, headers });
  };
  let res = await send();
  if (res.status === 401) {
    setAdminToken(null); // the stored token (if any) was rejected
    const entered = (window.prompt("This server needs an admin token to save samples or fine-tune:") || "").trim();
    if (entered && !PRINTABLE_ASCII.test(entered)) {
      // Thrown so the caller's error toast shows this, not the server's generic 401 message.
      throw new Error("The admin token can only contain plain ASCII characters.");
    }
    if (entered) {
      setAdminToken(entered);
      res = await send();
    }
  }
  return res;
}

function applyTrainingAvailability(enabled) {
  const ids = [
    "btn-save-feedback", "btn-finetune", "btn-finetune-lab",
    "btn-s2-save-feedback", "btn-s2-finetune", "btn-s2-finetune-lab",
  ];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (el) el.hidden = !enabled;
  }
}

function updateSavedCount(total) {
  state.savedCount = total;
  document.getElementById("saved-count-btn").textContent = String(total);
  document.getElementById("saved-count-lab").textContent = String(total);
  document.getElementById("spec-user-samples").textContent = String(total);
  btnFinetune.disabled = total === 0 || state.busy;
  btnFinetuneLab.disabled = total === 0 || state.busy;
}

function updateS2SavedCount(total) {
  state.s2SavedCount = total;
  document.getElementById("s2-saved-count-btn").textContent = String(total);
  document.getElementById("s2-saved-count-lab").textContent = String(total);
  document.getElementById("s2-spec-user-samples").textContent = String(total);
  btnS2Finetune.disabled = total === 0 || state.busy;
  btnS2FinetuneLab.disabled = total === 0 || state.busy;
}

btnS2SaveFeedback.addEventListener("click", async () => {
  const b64 = state.lastResult?.normalized_2d_b64;
  const latex = latexEditInput.value.trim();
  if (!b64 || !latex) {
    showToast("Recognize an expression and verify the LaTeX label first.");
    return;
  }
  btnS2SaveFeedback.disabled = true;
  try {
    const res = await trainingFetch("/api/stage2-feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ normalized_2d_b64: b64, latex }),
    });
    const data = await readJson(res);
    if (!res.ok) throw new Error(errorDetail(data, "Failed to save 2D sample."));
    updateS2SavedCount(data.user_stage2_total || 0);
    showToast(`Saved 2D sample (${data.canonical_latex})!`);
    await loadModelInfo();
  } catch (err) {
    showToast(err.message);
  } finally {
    btnS2SaveFeedback.disabled = !state.lastResult?.normalized_2d_b64;
  }
});

async function runStage2Finetune() {
  if (state.busy) return;
  state.busy = true;
  btnS2Finetune.disabled = true;
  btnS2FinetuneLab.disabled = true;
  showToast("Fine-tuning Stage 2 Transformer on your 2D handwriting…", 6500);

  try {
    const res = await trainingFetch("/api/stage2-finetune", { method: "POST" });
    const data = await readJson(res);
    if (!res.ok) throw new Error(errorDetail(data, "Stage 2 fine-tuning failed."));

    const s = data.stats;
    const msg = s.accepted === false
      ? `Stage 2 fine-tune not applied: ${s.reason} The previous weights are still in use.`
      : `Fine-tuned Stage 2 in ${s.seconds}s on ${s.user_samples} saved 2D expressions! ` +
        `Your exact match: ${(s.user_exact_before * 100).toFixed(0)}% → ${(s.user_exact_after * 100).toFixed(0)}% · ` +
        `Val token acc: ${(s.val_tok_acc_after * 100).toFixed(2)}%`;

    const s2Report = document.getElementById("s2-finetune-report");
    s2Report.className = s.accepted === false ? "notice-strip is-error" : "notice-strip is-success";
    s2Report.textContent = msg;
    s2Report.hidden = false;

    showToast(msg, 5500);
    await loadModelInfo();
    if (state.strokes.length > 0 || state.uploadedFile) {
      await runRecognition();
    }
  } catch (err) {
    showToast(err.message, 4500);
  } finally {
    state.busy = false;
    updateS2SavedCount(state.s2SavedCount);
  }
}

btnS2Finetune.addEventListener("click", runStage2Finetune);
btnS2FinetuneLab.addEventListener("click", runStage2Finetune);

// ---------------------------------------------------------------------------
// Model Info & Lab View (Stage 2 + Stage 1.8)
// ---------------------------------------------------------------------------

let cachedInfo = null;

function updateTopStatusPill() {
  const dot = document.getElementById("status-dot");
  const text = document.getElementById("status-text");
  if (!cachedInfo) return;

  if (state.engine === "stage2") {
    const s2 = cachedInfo.stage2 || {};
    const m2 = s2.metrics || {};
    if (s2.loaded) {
      dot.className = "status-dot ready";
      const rate = m2.test_expr_rate ? `${(m2.test_expr_rate * 100).toFixed(1)}% ExpRate` : "ready";
      text.textContent = `Stage 2 · ${rate} · ${s2.device.toUpperCase()}`;
    } else {
      dot.className = "status-dot error";
      text.textContent = "Stage 2 not trained yet";
    }
  } else {
    const m1 = cachedInfo.metrics || {};
    if (cachedInfo.loaded) {
      dot.className = "status-dot ready";
      const accStr = m1.test_acc ? `${(m1.test_acc * 100).toFixed(2)}% test` : "ready";
      text.textContent = `Stage 1.8 · ${accStr} · ${cachedInfo.device.toUpperCase()}`;
    } else {
      dot.className = "status-dot error";
      text.textContent = "Stage 1.8 not trained";
    }
  }
}

async function loadModelInfo(initialBoot = false) {
  const dot = document.getElementById("status-dot");
  const text = document.getElementById("status-text");

  try {
    const res = await fetch("/api/model-info");
    const info = await res.json();
    cachedInfo = info;
    applyTrainingAvailability(info.training_enabled !== false);
    state.stage1Loaded = Boolean(info.loaded);
    state.stage2Loaded = Boolean(info.stage2?.loaded);
    state.classes = info.classes || [];
    updateSavedCount(info.user_sample_total || 0);
    updateS2SavedCount(info.stage2?.user_stage2_total || 0);

    if (initialBoot && !state.stage2Loaded && state.stage1Loaded) {
      setEngine("stage1", false);
    } else {
      updateTopStatusPill();
    }

    // Populate Stage 2 Model Lab
    const s2 = info.stage2 || {};
    const m2 = s2.metrics || {};
    const s2Pill = document.getElementById("s2-status-pill");
    if (s2.loaded) {
      s2Pill.className = "mono lab-badge ready";
      s2Pill.textContent = `Loaded on ${String(s2.device || "cuda").toUpperCase()}`;
    } else {
      s2Pill.className = "mono lab-badge";
      s2Pill.textContent = "Pending checkpoint";
    }

    document.getElementById("s2-spec-arch").textContent = m2.architecture || "ResNet-SE + 2D PE + Transformer";
    document.getElementById("s2-spec-params").textContent = m2.parameters ? m2.parameters.toLocaleString() : "—";
    document.getElementById("s2-spec-expr").textContent = m2.test_expr_rate
      ? `${(m2.test_expr_rate * 100).toFixed(2)}% (${(m2.test_samples || 1000).toLocaleString()} tests)`
      : "—";
    document.getElementById("s2-spec-sym").textContent = m2.test_symbolic_acc
      ? `${(m2.test_symbolic_acc * 100).toFixed(2)}%`
      : "—";
    document.getElementById("s2-spec-tok").textContent = m2.test_token_acc
      ? `${(m2.test_token_acc * 100).toFixed(2)}%`
      : "—";
    const visToks = m2.visual_tokens || 576;
    const gridW = m2.grid_width || (visToks / 12);
    document.getElementById("s2-spec-input").textContent = `1×96×384 → ${visToks} tokens (12×${gridW})`;
    document.getElementById("s2-spec-device").textContent = m2.device || s2.device || "—";
    document.getElementById("s2-spec-beam").textContent = m2.beam_width ? `Beam Width = ${m2.beam_width}` : "Beam Width = 4";
    document.getElementById("s2-spec-finetunes").textContent = String(s2.finetuned_runs ?? 0);

    const catBars = document.getElementById("stage2-cat-bars");
    catBars.innerHTML = "";
    const perCat = m2.per_category || {};
    Object.entries(perCat).forEach(([cat, st]) => {
      const exprPct = ((st.expr_rate || 0) * 100).toFixed(1);
      const symPct = ((st.symbolic_acc || 0) * 100).toFixed(1);
      const row = document.createElement("div");
      row.className = "cat-bar-row mono";
      row.innerHTML = `
        <span class="cat-name">${cat}</span>
        <div class="cls-bar-track"><div class="cls-bar-fill ${st.expr_rate < 0.85 ? "warn" : ""}" style="width:${exprPct}%"></div></div>
        <span>${exprPct}% / ${symPct}%</span>
      `;
      catBars.appendChild(row);
    });

    const q = `?t=${Date.now()}`;
    if (s2.artifacts?.["stage2_curves.png"]) {
      document.getElementById("img-s2-curves").src = `/artifacts/stage2_curves.png${q}`;
    }
    if (s2.artifacts?.["stage2_predictions.png"]) {
      document.getElementById("img-s2-preds").src = `/artifacts/stage2_predictions.png${q}`;
    }
    if (s2.artifacts?.["stage2_sample_grid.png"]) {
      document.getElementById("img-s2-grid").src = `/artifacts/stage2_sample_grid.png${q}`;
    }

    // Populate Stage 1.8 Model Lab
    const m = info.metrics || {};
    document.getElementById("spec-arch").textContent = m.architecture || "MathSymbolCNN-SE";
    document.getElementById("spec-params").textContent = m.parameters ? m.parameters.toLocaleString() : "—";
    document.getElementById("spec-test-acc").textContent = m.test_acc ? `${(m.test_acc * 100).toFixed(2)}%` : "—";
    document.getElementById("spec-real-acc").textContent = m.real_human_test_acc
      ? `${(m.real_human_test_acc * 100).toFixed(2)}% (${(m.real_human_test_samples || 0).toLocaleString()})`
      : "—";
    document.getElementById("spec-val-acc").textContent = m.best_val_acc ? `${(m.best_val_acc * 100).toFixed(2)}%` : "—";
    document.getElementById("spec-cal-tta").textContent = m.temperature
      ? `T = ${Number(m.temperature).toFixed(2)} · 5-view TTA`
      : "5-view TTA";
    document.getElementById("spec-device").textContent = m.device || info.device;
    document.getElementById("spec-split").textContent = m.train_samples
      ? `${m.train_samples.toLocaleString()} / ${m.val_samples.toLocaleString()} / ${m.test_samples.toLocaleString()}`
      : "—";
    document.getElementById("spec-finetunes").textContent = String(info.finetuned_runs ?? 0);

    const barsEl = document.getElementById("per-class-bars");
    barsEl.innerHTML = "";
    const perClass = m.per_class_acc || {};
    state.classes.forEach((c) => {
      const acc = perClass[c.name];
      if (acc === undefined) return;
      const pct = (acc * 100).toFixed(1);
      const row = document.createElement("div");
      row.className = "cls-bar-row mono";
      row.innerHTML = `
        <span class="cls-bar-sym">${c.display}</span>
        <div class="cls-bar-track"><div class="cls-bar-fill ${acc < 0.97 ? "warn" : ""}" style="width:${pct}%"></div></div>
        <span>${pct}%</span>
      `;
      barsEl.appendChild(row);
    });

    if (info.artifacts?.["training_curves.png"]) {
      document.getElementById("img-curves").src = `/artifacts/training_curves.png${q}`;
    }
    if (info.artifacts?.["confusion_matrix.png"]) {
      document.getElementById("img-confusion").src = `/artifacts/confusion_matrix.png${q}`;
    }
    if (info.artifacts?.["sample_grid.png"]) {
      document.getElementById("img-samples").src = `/artifacts/sample_grid.png${q}`;
    }
  } catch {
    dot.className = "status-dot error";
    text.textContent = "Server offline";
  }
}

// ---------------------------------------------------------------------------
// Tab Switching & Keyboard Shortcuts
// ---------------------------------------------------------------------------

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.view;
    document.body.dataset.view = target;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.getElementById("view-scratchpad").hidden = target !== "scratchpad";
    document.getElementById("view-page").hidden = target !== "page";
    document.getElementById("view-lab").hidden = target !== "lab";
    if (target === "scratchpad") resizeCanvases();
  });
});

window.addEventListener("keydown", (e) => {
  if (document.getElementById("view-scratchpad").hidden) return; // these shortcuts belong to the drawing pad
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    btnUndo.click();
  } else if (e.key === "Enter") {
    e.preventDefault();
    runRecognition();
  } else if (e.key === "Escape") {
    clearAll();
  }
});

window.addEventListener("resize", resizeCanvases);

// Boot
setEngine("stage2", false);
resizeCanvases();
loadModelInfo(true);
