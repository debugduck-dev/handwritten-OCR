/* InkMath — Interactive Drawing Canvas, CNN Inspector, and Active-Learning UI */

const state = {
  classes: [],
  strokes: [],           // Array of { width, points: [{x, y}] }
  currentStroke: null,
  drawing: false,
  uploadedFile: null,    // File object when user uploads a photo
  uploadedImg: null,     // HTMLImageElement preview when photo uploaded
  photoCrop: null,       // Normalized { x, y, w, h } in 0..1 on uploaded photo
  cropDrag: null,        // Active drag rect { x0, y0, x1, y1 } in canvas CSS coords
  lastResult: null,      // Latest /api/recognize payload
  editedTokens: [],      // Array of { class_name, line_index, is_superscript }
  savedCount: 0,
  busy: false,
};

// DOM refs
const drawCanvas = document.getElementById("draw-canvas");
const overlayCanvas = document.getElementById("overlay-canvas");
const drawCtx = drawCanvas.getContext("2d");
const overlayCtx = overlayCanvas.getContext("2d");
const canvasStage = document.getElementById("canvas-stage");
const placeholder = document.getElementById("canvas-placeholder");
const photoBanner = document.getElementById("photo-banner");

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

const exprDisplay = document.getElementById("expr-display");
const answerLabel = document.getElementById("answer-label");
const answerDisplay = document.getElementById("answer-display");
const decimalBadge = document.getElementById("decimal-badge");
const inferenceMeta = document.getElementById("inference-meta");
const noticeStrip = document.getElementById("notice-strip");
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
  if (state.lastResult) drawOverlayBoxes();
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
    // Draw uploaded photo centered & aspect-fitted inside the stage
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

  // Draw active or saved photo crop selection mask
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

  if (!toggleBoxes.checked || !state.lastResult || !state.lastResult.symbols?.length) return;

  const [imgW, imgH] = state.lastResult.image_size;
  if (!imgW || !imgH) return;

  // Map cropped-image bbox coords back to CSS pixels in canvasStage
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
// API Calls: Recognize, Override-Solve, Feedback, Fine-tune, Model Info
// ---------------------------------------------------------------------------

function classDisplay(clsName) {
  const found = state.classes.find((c) => c.name === clsName);
  return found ? found.display : clsName;
}

function resetResultUI() {
  exprDisplay.textContent = "—";
  answerLabel.textContent = "SymPy Result";
  answerDisplay.textContent = "—";
  answerDisplay.classList.remove("is-error");
  decimalBadge.hidden = true;
  inferenceMeta.textContent = "";
  noticeStrip.hidden = true;
  btnSaveFeedback.disabled = true;
  symbolGrid.innerHTML =
    '<div class="empty-inspector">Draw an expression and press <strong>Recognize &amp; Solve</strong> (or <kbd>Enter</kbd>) to inspect every segmented crop, CNN confidence score, and correction control.</div>';
}

function renderSolveOutput(data, inferenceMs = null) {
  exprDisplay.textContent = data.display_expression || "—";

  const labelMap = {
    evaluation: "Evaluated Answer",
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
    answerDisplay.textContent = data.result_text || "—";
    answerDisplay.classList.remove("is-error");
    if (data.decimal_value) {
      decimalBadge.textContent = `≈ ${data.decimal_value}`;
      decimalBadge.hidden = false;
    } else {
      decimalBadge.hidden = true;
    }
  }

  if (inferenceMs !== null) {
    const nSym = data.symbols ? data.symbols.length : state.editedTokens.length;
    inferenceMeta.textContent = `${nSym} symbol${nSym === 1 ? "" : "s"} · ${inferenceMs} ms`;
  }

  if (data.notes && data.notes.length > 0) {
    noticeStrip.className = "notice-strip";
    noticeStrip.textContent = data.notes.join("  ");
    noticeStrip.hidden = false;
  } else {
    noticeStrip.hidden = true;
  }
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

    const res = await fetch("/api/recognize", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Recognition failed.");
    }

    state.lastResult = data;
    state.editedTokens = (data.symbols || []).map((s) => ({
      class_name: s.resolved_class,
      line_index: s.line_index || 0,
      is_superscript: Boolean(s.is_superscript),
    }));

    renderSolveOutput(data, data.inference_ms);
    renderSymbolTiles(data.symbols);
    drawOverlayBoxes();
  } catch (err) {
    noticeStrip.className = "notice-strip is-error";
    noticeStrip.textContent = err.message;
    noticeStrip.hidden = false;
  } finally {
    state.busy = false;
    btnRecognize.disabled = false;
    btnRecognize.innerHTML =
      '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg> Recognize &amp; Solve';
  }
}

async function reSolveFromEdits() {
  if (!state.editedTokens.length) return;
  try {
    const res = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tokens: state.editedTokens }),
    });
    const data = await res.json();
    if (res.ok) {
      renderSolveOutput(data, state.lastResult?.inference_ms ?? null);
    }
  } catch {
    // Ignore transient network errors during rapid edits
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
    const res = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ samples }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to save samples.");
    updateSavedCount(data.user_sample_total);
    showToast(`Saved ${data.saved} symbol${data.saved === 1 ? "" : "s"} to your handwriting dataset!`);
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
    const res = await fetch("/api/finetune", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Fine-tuning failed.");

    const s = data.stats;
    const msg =
      `Fine-tuned in ${s.seconds}s on ${s.user_samples} saved symbols! ` +
      `Your handwriting acc: ${(s.user_acc_before * 100).toFixed(1)}% → ${(s.user_acc_after * 100).toFixed(1)}% · ` +
      `Val acc: ${(s.val_acc_after * 100).toFixed(2)}%`;

    const labReport = document.getElementById("finetune-report");
    labReport.className = "notice-strip is-success";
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

function updateSavedCount(total) {
  state.savedCount = total;
  document.getElementById("saved-count-btn").textContent = String(total);
  document.getElementById("saved-count-lab").textContent = String(total);
  document.getElementById("spec-user-samples").textContent = String(total);
  btnFinetune.disabled = total === 0 || state.busy;
  btnFinetuneLab.disabled = total === 0 || state.busy;
}

// ---------------------------------------------------------------------------
// Model Info & Lab View
// ---------------------------------------------------------------------------

async function loadModelInfo() {
  const dot = document.getElementById("status-dot");
  const text = document.getElementById("status-text");

  try {
    const res = await fetch("/api/model-info");
    const info = await res.json();
    state.classes = info.classes || [];
    updateSavedCount(info.user_sample_total || 0);

    const m = info.metrics || {};
    if (info.loaded) {
      dot.className = "status-dot ready";
      const accStr = m.test_acc ? `${(m.test_acc * 100).toFixed(2)}% test` : "ready";
      text.textContent = `${accStr} · ${info.device.toUpperCase()}`;
    } else {
      dot.className = "status-dot error";
      text.textContent = "Not trained yet";
    }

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
    document.getElementById("spec-finetunes").textContent = String(m.finetuned_runs || 0);

    // Per-class test accuracy bars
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

    // Bust cache on training diagnostic plots
    const q = `?t=${Date.now()}`;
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
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.getElementById("view-scratchpad").hidden = target !== "scratchpad";
    document.getElementById("view-lab").hidden = target !== "lab";
    if (target === "scratchpad") resizeCanvases();
  });
});

window.addEventListener("keydown", (e) => {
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
resizeCanvases();
loadModelInfo();
