import * as pdfjs from "./vendor/pdf.min.mjs";
pdfjs.GlobalWorkerOptions.workerSrc = new URL("./vendor/pdf.worker.min.mjs", import.meta.url).href;

const $ = id => document.getElementById(id);
const SECTIONS = { problem: "Problem", method: "Method", results: "Results", limitations: "Limitations" };
let state = null; // the open paper: { file, id, pdf, pages, breakdown, check, gap, history }
let opening = false;

const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

async function api(path, options) {
  let response;
  try { response = await fetch(path, options); }
  catch { throw new Error("Could not reach the server. Check your connection and try again."); }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(typeof body.detail === "string" ? body.detail : "The server could not handle this request.");
    error.status = response.status;
    throw error;
  }
  return response;
}
const upload = file => api("api/papers", { method: "POST", body: file }).then(r => r.json());

// ---------- Opening a paper ----------
async function open(file) {
  if (opening) return;
  if (file.size > 15 * 1024 * 1024) { $("startError").textContent = "This PDF is larger than 15 MB."; return; }
  const label = $("drop").querySelector("strong");
  opening = true;
  $("startError").textContent = "";
  label.textContent = "Opening your paper";
  // The free server sleeps when idle, so its first answer can take up to a minute.
  const slow = setTimeout(() => { label.textContent = "Waking the server, about a minute"; }, 6000);
  try {
    const uploaded = await upload(file);
    const pdf = await pdfjs.getDocument({ data: await file.arrayBuffer() }).promise;
    const current = state = { file, id: uploaded.id, pdf, pages: [], history: [] };
    $("start").hidden = true;
    $("reader").hidden = $("paperActions").hidden = false;
    renderPaper(current);
    analyze(current);
  } catch (error) {
    $("startError").textContent = error.message;
  } finally {
    clearTimeout(slow);
    opening = false;
    label.textContent = "Choose a PDF";
  }
}

async function renderPaper(current) {
  const host = $("paper");
  host.replaceChildren();
  host.scrollTop = 0;
  current.width = host.clientWidth;
  const run = current.run = (current.run || 0) + 1;
  const width = Math.min(Math.max(host.clientWidth - (innerWidth > 860 ? 48 : 20), 280), 900);
  const observer = new IntersectionObserver(entries => entries.forEach(entry => {
    if (entry.isIntersecting) { observer.unobserve(entry.target); draw(current.pages[entry.target.dataset.index]); }
  }), { root: host, rootMargin: "600px" });

  async function draw({ page, viewport, box }) {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const canvas = el("canvas", { width: viewport.width * ratio, height: viewport.height * ratio });
    box.prepend(canvas);
    await page.render({ canvasContext: canvas.getContext("2d"), viewport, transform: [ratio, 0, 0, ratio, 0, 0] }).promise;
  }
  for (let n = 1; n <= current.pdf.numPages; n++) {
    const page = await current.pdf.getPage(n);
    if (state !== current || current.run !== run) return;
    const viewport = page.getViewport({ scale: width / page.getViewport({ scale: 1 }).width });
    const box = el("div", { className: "page" }, el("span", { className: "page-number", textContent: n }));
    box.dataset.index = n - 1;
    box.style.cssText = `width:${viewport.width}px;height:${viewport.height}px`;
    current.pages.push({ page, viewport, box });
    host.append(box);
    observer.observe(box);
  }
  current.laidOut = true;
  highlightAll(current);
}

// ---------- Highlighting evidence on the page ----------
// Compare letters and digits only, so line breaks, hyphens and spacing in the PDF do not matter.
const letters = text => [...text.normalize("NFKC").toLowerCase()].filter(c => /[\p{L}\p{N}]/u.test(c));

async function highlight(current, section, { quote, page: number }) {
  const target = current.pages[number - 1];
  if (!target) return;
  const { items } = await target.page.getTextContent();
  const chars = [], origin = [];
  items.forEach((item, i) => [...(item.str || "")].forEach((char, at, all) => letters(char).forEach(c => {
    chars.push(c);
    origin.push({ i, at, length: all.length });
  })));
  const needle = letters(quote);
  const found = chars.join("").indexOf(needle.join(""));
  if (found < 0 || state !== current) return;
  const spans = new Map();
  origin.slice(found, found + needle.length).forEach(({ i, at, length }) => {
    const span = spans.get(i) || { from: at, length };
    span.to = at + 1;
    spans.set(i, span);
  });
  [...spans].forEach(([i, { from, to, length }], order) => {
    const [, , c, d, x, y] = pdfjs.Util.transform(target.viewport.transform, items[i].transform);
    const height = Math.hypot(c, d), full = items[i].width * target.viewport.scale;
    const mark = el("div", { className: `hl ${section}` });
    mark.style.cssText = `left:${x + full * from / length}px;top:${y - height * .9}px;width:${full * (to - from) / length}px;height:${height * 1.2}px;animation-delay:${Math.min(order * 90, 900)}ms`;
    target.box.append(mark);
  });
}
function highlightAll(current) {
  if (!current.laidOut || !current.breakdown || current.marked) return;
  current.marked = true;
  for (const [section, proof] of Object.entries(current.breakdown.evidence)) if (proof.page) highlight(current, section, proof);
}
function showPage(number, section) {
  const box = state.pages[number - 1]?.box;
  if (!box) return;
  showTab(true);
  const mark = section && box.querySelector(`.hl.${section}`);
  const behavior = matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
  (mark || box).scrollIntoView({ behavior, block: mark ? "center" : "start" });
}

// ---------- Analysis ----------
function setStatus(text, kind = "") {
  $("status").textContent = text;
  $("status").className = `status ${kind}`;
}

async function analyze(current) {
  ["sections", "check", "gap", "messages"].forEach(id => $(id).replaceChildren());
  document.querySelectorAll(".hl").forEach(mark => mark.remove());
  Object.assign(current, { breakdown: null, check: null, gap: null, marked: false, history: [] });
  $("chat").hidden = $("download").disabled = true;
  $("title").textContent = "Reading the paper";
  setStatus("Finding the main points. This can take a minute or two", "busy");
  try {
    const response = await api(`api/papers/${current.id}/analyze`, { method: "POST" }).catch(async error => {
      if (error.status !== 404) throw error;
      await upload(current.file); // the server restarted and forgot this paper
      return api(`api/papers/${current.id}/analyze`, { method: "POST" });
    });
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = "", finished = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (state !== current) { reader.cancel(); return; }
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines.filter(Boolean)) {
        const event = JSON.parse(line);
        if (event.step === "error") throw new Error(event.message);
        if (event.step === "done") finished = true;
        else if (event.step !== "working") show(current, event);
      }
    }
    if (!finished) throw new Error("The connection closed before the analysis finished.");
    const found = Object.values(current.breakdown.evidence).filter(e => e.page).length;
    setStatus(`Found ${found} of 4 supporting quotes in your PDF.`);
  } catch (error) {
    if (state !== current) return;
    setStatus(`${error.message} `, "failed");
    $("status").append(el("button", { className: "link", textContent: "Run the analysis again", onclick: () => analyze(current) }));
  }
}

function show(current, { step, data }) {
  if (step === "breakdown") {
    current.breakdown = data;
    $("title").textContent = data.title;
    for (const [key, label] of Object.entries(SECTIONS)) {
      const proof = data.evidence[key];
      $("sections").append(el("article", { className: `point ${key}` },
        el("h2", {}, el("span", { textContent: label })),
        el("p", { textContent: data[key] }),
        proof.page
          ? el("button", { className: "quote", onclick: () => showPage(proof.page, key) }, `“${proof.quote}”`, el("b", { textContent: `Show on page ${proof.page}` }))
          : el("p", { className: "unproven", textContent: "No matching quote was found in the PDF. Check this point yourself." })));
    }
    highlightAll(current);
    $("chat").hidden = $("download").disabled = false;
    setStatus("Checking the summary and looking for research gaps", "busy");
  } else if (step === "check") {
    current.check = data;
    const fine = data.verdict === "accurate", fix = data.corrected_summary;
    const box = el("div", { className: "finding" }, el("h2", { textContent: "Second check" }),
      el("p", { textContent: fine ? "A second AI pass compared the summary with the paper and found no unsupported claims." : asText(data.issues_found) || "The second pass was not satisfied, but gave no details." }));
    if (!fine && fix && fix !== "No correction needed") box.append(el("p", { textContent: `Suggested correction: ${asText(fix)}` }));
    $("check").append(box);
  } else if (step === "gap") {
    current.gap = data;
    const box = el("div", { className: "finding" }, el("h2", { textContent: "Possible research gap" }));
    if (data.has_opportunity === true) {
      box.append(el("p", { textContent: asText(data.gap_description) }));
      if (data.potential_angle && data.potential_angle !== "None") box.append(el("p", { textContent: `One way to study it: ${asText(data.potential_angle)}` }));
    } else box.append(el("p", { textContent: "The paper's stated limitations do not point to a clear opening." }));
    $("gap").append(box);
  }
}
// Models sometimes return a list or object where text was requested.
function asText(value) {
  if (value == null) return "";
  return typeof value === "object" ? Object.values(value).map(asText).join(" ") : String(value);
}

// ---------- Questions ----------
// Replies become DOM nodes, never HTML, so text from a paper cannot run as code.
function inline(text) {
  return text.split(/(\*\*[^*]+\*\*|\[pp?\.\s*[^\]]+\])/g).filter(Boolean).flatMap(part => {
    if (part.startsWith("**") && part.length > 4) return [el("strong", { textContent: part.slice(2, -2) })];
    if (/^\[pp?\./.test(part)) return [...part.matchAll(/\d+/g)].flatMap(([n]) => [el("button", { className: "cite", textContent: `p. ${n}`, title: `Show page ${n}`, onclick: () => showPage(+n) })]);
    return [part];
  });
}
function rich(text) {
  const nodes = [];
  let list = null;
  text = text.replace(/\s*\[summary\]/gi, "");
  for (const raw of text.split("\n")) {
    const line = raw.trim().replace(/^#+\s*/, "");
    const bullet = line.match(/^(?:[-*•]|(\d+)[.)])\s+(.*)/);
    if (bullet) {
      const tag = bullet[1] ? "OL" : "UL";
      if (list?.tagName !== tag) nodes.push(list = el(tag));
      list.append(el("li", {}, ...inline(bullet[2])));
    } else if (line) {
      list = null;
      nodes.push(el("p", {}, ...inline(line)));
    }
  }
  return nodes;
}

async function ask(question) {
  const current = state;
  if (!question || current.asking) return;
  current.asking = true;
  const buttons = [...document.querySelectorAll("#prompts button, #ask button")];
  buttons.forEach(b => { b.disabled = true; });
  const history = [...current.history, { role: "user", content: question }];
  const waiting = el("p", { className: "msg status busy", textContent: "Searching the paper" });
  $("messages").append(el("p", { className: "msg user", textContent: question }), waiting);
  waiting.scrollIntoView({ block: "center" });
  const b = current.breakdown;
  const summary = [`Title: ${b.title}`, ...Object.keys(SECTIONS).map(k => `${SECTIONS[k]}: ${b[k]}`)].join("\n").slice(0, 8000);
  const request = () => api(`api/papers/${current.id}/chat`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ summary, history: history.slice(-9) }),
  }).then(r => r.json());
  try {
    const reply = await request().catch(async error => {
      if (error.status !== 404) throw error;
      await upload(current.file);
      return request();
    });
    if (state !== current) return;
    const answer = el("div", { className: "msg" }, ...rich(reply.content));
    if (reply.bad_citations.length) answer.append(el("p", { className: "warn", textContent: `This answer cites page ${reply.bad_citations.join(", ")}, which was not among the passages it was given. Check it in the paper.` }));
    waiting.replaceWith(answer);
    current.history = [...history, { role: "assistant", content: reply.content.slice(0, 8000) }];
    answer.scrollIntoView({ block: "nearest" });
  } catch (error) {
    waiting.className = "msg warn";
    waiting.textContent = error.message;
    if (state === current && !$("question").value) $("question").value = question;
  } finally {
    current.asking = false;
    buttons.forEach(b => { b.disabled = false; });
  }
}

// ---------- Export and controls ----------
function downloadNotes() {
  const { breakdown: b, check, gap, history } = state;
  const lines = [`# ${b.title}`, ""];
  for (const [key, label] of Object.entries(SECTIONS)) {
    const proof = b.evidence[key];
    lines.push(`## ${label}`, b[key], "", proof.page ? `> "${proof.quote}" (p. ${proof.page})` : "_No matching quote found in the PDF._", "");
  }
  if (check) lines.push("## Second check", check.verdict === "accurate" ? "No unsupported claims found." : asText(check.issues_found), "");
  if (gap?.has_opportunity === true) lines.push("## Possible research gap", asText(gap.gap_description), "", asText(gap.potential_angle), "");
  if (history.length) lines.push("## Questions", ...history.map(m => `${m.role === "user" ? `**${m.content}**` : m.content}\n`));
  const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/markdown" }));
  el("a", { href: url, download: "paper-notes.md" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function showTab(paper) {
  $("reader").classList.toggle("show-paper", paper);
  $("tabPaper").setAttribute("aria-pressed", paper);
  $("tabNotes").setAttribute("aria-pressed", !paper);
}

$("file").onchange = e => {
  const [file] = e.target.files;
  if (file) open(file);
  e.target.value = "";
};
["dragover", "dragleave", "drop"].forEach(type => addEventListener(type, e => {
  e.preventDefault();
  $("drop").classList.toggle("over", type === "dragover");
  if (type === "drop" && !state && e.dataTransfer.files[0]) open(e.dataTransfer.files[0]);
}));
$("sample").onclick = async () => {
  try { open(new File([await (await api("sample.pdf")).blob()], "sample.pdf", { type: "application/pdf" })); }
  catch (error) { $("startError").textContent = error.message; }
};
$("another").onclick = () => {
  state?.pdf.destroy();
  state = null;
  $("start").hidden = false;
  $("reader").hidden = $("paperActions").hidden = true;
  showTab(false);
};
let resizing;
addEventListener("resize", () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => {
    const width = $("paper").clientWidth;
    if (!state?.laidOut || !width || width === state.width) return;
    Object.assign(state, { pages: [], laidOut: false, marked: false });
    renderPaper(state);
  }, 250);
});
$("download").onclick = downloadNotes;
$("tabPaper").onclick = () => showTab(true);
$("tabNotes").onclick = () => showTab(false);
$("ask").onsubmit = e => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (state.asking) return;
  $("question").value = "";
  ask(question);
};
$("prompts").onclick = e => { if (e.target.tagName === "BUTTON") ask(e.target.textContent); };
