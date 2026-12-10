/* InkMath — Page Reader tab. Uses renderMathInto, readJson, errorDetail and showToast from app.js. */

(() => {
  const el = (id) => document.getElementById(id);
  const input = el("page-input");
  const uploadBtn = el("btn-page-upload");
  const copyBtn = el("btn-page-copy");
  const status = el("page-status");
  const list = el("page-lines");
  const words = el("page-words");
  const photo = el("page-photo-img");
  let reading = false;

  function setStatus(text, isError = false) {
    status.hidden = !text;
    status.textContent = text;
    status.classList.toggle("is-error", isError);
  }

  async function checkAvailable() {
    if (reading) return;
    try {
      const res = await fetch("/api/page-reader-info");
      const info = await readJson(res);
      if (!res.ok) throw new Error(errorDetail(info, "Could not check the page reader."));
      uploadBtn.disabled = !info.available;
      uploadBtn.dataset.loaded = info.loaded ? "1" : "";
      if (!info.available) setStatus(info.problem, true);
      else if (status.classList.contains("is-error")) setStatus("");
    } catch {
      setStatus("Cannot reach the InkMath server. Check that it is running, then open this tab again.", true);
    }
  }

  function clearLines() {
    list.replaceChildren();
    words.hidden = true;
    words.open = false;
    words.querySelector("ul").replaceChildren();
    copyBtn.hidden = true;
    el("page-summary").textContent = "";
  }

  function lineItem(line, number) {
    const li = document.createElement("li");
    li.className = "page-line";
    li.classList.toggle("is-unsure", line.unsure);

    const label = document.createElement("span");
    label.className = "page-line-label mono";
    label.textContent = line.label;

    const math = document.createElement("div");
    math.className = "page-line-math";
    renderMathInto(math, line.latex, line.latex);

    const flag = document.createElement("span");
    flag.className = "page-line-flag";
    flag.textContent = line.unsure ? "Check this" : "";

    const edit = document.createElement("input");
    edit.className = "latex-input mono";
    edit.type = "text";
    edit.spellcheck = false;
    edit.value = line.latex;
    edit.setAttribute("aria-label", `LaTeX for line ${number}`);
    edit.addEventListener("input", () => renderMathInto(math, edit.value, edit.value));

    li.append(label, math, flag, edit);
    return li;
  }

  function showResult(data) {
    const maths = data.lines.filter((l) => l.kind === "math");
    const skipped = data.lines.filter((l) => l.kind === "words");
    list.replaceChildren(...maths.map((line, i) => lineItem(line, i + 1)));
    copyBtn.hidden = maths.length === 0;

    const unsure = maths.filter((l) => l.unsure).length;
    const count = `${maths.length} ${maths.length === 1 ? "line" : "lines"}`;
    el("page-summary").textContent = `${count}${unsure ? `, ${unsure} to check` : ""} · ${data.seconds} s`;

    words.hidden = skipped.length === 0;
    words.querySelector("summary").textContent = `Lines with only words (${skipped.length})`;
    words.querySelector("ul").replaceChildren(
      ...skipped.map((line) => {
        const li = document.createElement("li");
        renderMathInto(li, `${line.label ? `\\text{${line.label} }` : ""}${line.latex}`, line.latex);
        return li;
      }),
    );

    if (data.cut_off) setStatus("This page was too long to finish, so the last lines may be wrong or missing. Try a photo of half the page.", true);
    else if (!maths.length) setStatus("No maths found on this photo. Try a closer, brighter photo.", true);
    else setStatus("The reader can still misread, skip or silently correct a line, even one that isn't marked. Compare it with the photo.");
  }

  async function readPage(file) {
    reading = true;
    uploadBtn.disabled = true;
    clearLines();
    if (photo.src) URL.revokeObjectURL(photo.src);
    photo.src = URL.createObjectURL(file);
    el("page-result").hidden = false;

    const started = Date.now();
    const hint = uploadBtn.dataset.loaded ? "Usually under a minute." : "The first page takes longer because the model has to load.";
    const tick = () => setStatus(`Reading the page… ${Math.round((Date.now() - started) / 1000)} s. ${hint}`);
    tick();
    const timer = setInterval(tick, 1000);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/api/read-page", { method: "POST", body: form });
      const data = await readJson(res);
      clearInterval(timer);
      if (!res.ok) throw new Error(errorDetail(data, "The page could not be read."));
      uploadBtn.dataset.loaded = "1";
      showResult(data);
    } catch (err) {
      clearInterval(timer);
      setStatus(err instanceof TypeError ? "Lost contact with the InkMath server." : err.message, true);
    } finally {
      reading = false;
      uploadBtn.disabled = false;
    }
  }

  uploadBtn.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    input.value = ""; // so the same photo can be chosen again
    if (file) readPage(file);
  });
  copyBtn.addEventListener("click", async () => {
    const latex = [...list.querySelectorAll(".latex-input")].map((i) => i.value).join("\n");
    try {
      await navigator.clipboard.writeText(latex);
      showToast("Copied");
    } catch {
      showToast("Could not copy. Select the LaTeX and copy it by hand.");
    }
  });
  el("tab-page").addEventListener("click", checkAvailable);
  checkAvailable();
})();
