const $ = (s) => document.querySelector(s);
const state = { script: "deva", last: null };

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

const SCHEME = { devanagari: "Devanagari", iast: "IAST", hk: "Harvard-Kyoto", latin: "Latin script", other: "" };
const MODE = {
  generated: (w) => `Written by ${w}. Every sentence cites a passage; uncited sentences are removed.`,
  extractive: () => "Quoted from the passages. Set GEMINI_API_KEY or an OpenAI-compatible endpoint for written answers.",
  extractive_fallback: () => "The answer model was unavailable, so the best-matching sentences are quoted.",
  abstained: () => "Not answered: the texts do not cover this question.",
};

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || res.statusText);
  return body;
}

function renderStatus(h) {
  const ocr = h.documents.reduce((n, d) => n + (d.ocr_pages || 0), 0);
  const pages = h.documents.reduce((n, d) => n + (d.pages || 0), 0);
  $("#status").innerHTML =
    `${h.documents.length} document${h.documents.length === 1 ? "" : "s"} · ${pages} pages (${ocr} by OCR) · ${h.chunks} passages<br>` +
    `search: lexical${h.dense ? " + multilingual vectors" : ""} · answers: ${h.writer}`;
  const row = (name, info, cls = "") =>
    `<li class="${cls}"><b>${esc(name)}</b><span>${info}</span><button type="button" class="remove" data-name="${esc(name)}">Remove</button></li>`;
  $("#docs").innerHTML =
    h.documents.map((d) => row(d.name, `${d.pages} pages · ${d.ocr_pages} OCR · ${d.chunks} passages`)).join("") +
      h.skipped.map((d) => row(d.name, `Not searchable. ${esc(d.reason)}`, "skipped")).join("") || "<li>No documents yet.</li>";
  if ("key_required" in h) $("#key").hidden = !h.key_required;
}

function withCitations(text) {
  return esc(text).replace(/\[(\d+)\]/g, (_, n) => `<a class="cite" href="#p${n}" data-n="${n}">${n}</a>`);
}

function renderPassages(r) {
  const cited = new Set(r.cited || []);
  $("#passages").innerHTML = r.passages
    .map((p, i) => {
      const text = state.script === "iast" ? p.iast : p.text;
      const ranks = Object.entries(p.ranks).map(([k, v]) => `${k} #${v}`).join(", ");
      return `<li class="passage ${cited.has(p.n) ? "cited" : ""}" id="p${p.n}" style="animation-delay:${i * 40}ms">
        <span class="num">${p.n}</span>
        <div>
          <p class="text ${state.script}">${esc(text)}</p>
          <div class="where">
            <span>${esc(p.source)}, page ${p.page}</span>
            ${p.method === "ocr" ? '<span class="ocr">read by OCR</span>' : ""}
            <span>match ${Math.round(p.coverage * 100)}%</span>
            <span title="Rank in each search signal">${ranks}</span>
          </div>
        </div>
        ${p.thumbnail ? `<button class="thumb" data-src="${p.thumbnail}" data-cap="${esc(p.source)}, page ${p.page}" aria-label="View page ${p.page}"><img src="${p.thumbnail}" alt="" loading="lazy"></button>` : "<span></span>"}
      </li>`;
    })
    .join("");
}

function render(r) {
  state.last = r;
  $("#result").hidden = false;
  const scheme = SCHEME[r.scheme] || "";
  $("#readas").innerHTML = r.devanagari_query
    ? `Read as <b>${esc(r.devanagari_query)}</b> (${scheme})`
    : scheme ? `Query in ${scheme} · ${r.ms} ms` : "";
  const ans = $("#answer");
  ans.className = `answer ${r.mode === "abstained" ? "abstained" : ""}`;
  ans.innerHTML = withCitations(r.answer);
  $("#answer-meta").textContent = (MODE[r.mode] || (() => ""))(r.writer) + `  ${r.ms} ms`;
  const old = document.querySelector(".low");
  if (old) old.remove();
  if (!r.confident && r.passages.length) {
    $("#answer-meta").insertAdjacentHTML("afterend", '<p class="low">The closest passages below are a weak match.</p>');
  }
  renderPassages(r);
}

async function ask(q) {
  $("#q").value = q;
  $("#go").disabled = true;
  try {
    render(await api("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }) }));
  } catch (e) {
    $("#result").hidden = false;
    $("#answer").textContent = e.message;
  } finally {
    $("#go").disabled = false;
  }
}

$("#ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#q").value.trim();
  if (q) ask(q);
});

document.querySelectorAll(".script-toggle button").forEach((b) =>
  b.addEventListener("click", () => {
    state.script = b.dataset.script;
    document.querySelectorAll(".script-toggle button").forEach((x) => x.classList.toggle("on", x === b));
    if (state.last) renderPassages(state.last);
  }),
);

document.addEventListener("click", (e) => {
  const t = e.target.closest(".thumb");
  if (!t) return;
  $("#viewer-img").src = t.dataset.src;
  $("#viewer-cap").textContent = t.dataset.cap;
  $("#viewer").showModal();
});

$("#file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  await changeLibrary(`Reading ${file.name}…`, `${file.name} added.`, "/api/documents", { method: "POST", body: form });
  e.target.value = "";
});

function note(text, failed = false) {
  $("#note").textContent = text;
  $("#note").classList.toggle("failed", failed);
}

async function changeLibrary(doing, done, path, opts) {
  note(doing);
  try {
    renderStatus(await api(path, { ...opts, headers: $("#key").value ? { "X-API-Key": $("#key").value } : {} }));
    note(done);
  } catch (err) {
    note(err.message, true);
  }
}

// The first click arms the button, the second one removes the document.
$("#docs").addEventListener("click", async (e) => {
  const b = e.target.closest(".remove");
  if (!b) return;
  if (!b.classList.contains("armed")) {
    b.classList.add("armed");
    b.textContent = "Remove for good?";
    return;
  }
  b.disabled = true;
  const name = b.dataset.name;
  await changeLibrary(`Removing ${name}…`, `${name} removed.`, `/api/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
  b.disabled = false;
});

$("#docs").addEventListener("focusout", (e) => {
  if (!e.target.classList.contains("armed")) return;
  e.target.classList.remove("armed");
  e.target.textContent = "Remove";
});

(async () => {
  try {
    renderStatus(await api("/api/health"));
  } catch {
    $("#status").textContent = "API unreachable";
  }
  const samples = await api("/api/samples").catch(() => []);
  $("#samples").innerHTML = samples.map((s) => `<button type="button" data-q="${esc(s.q)}">${esc(s.q)}<small>${s.note}</small></button>`).join("");
  $("#samples").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) ask(b.dataset.q);
  });
  const q = new URLSearchParams(location.search).get("q");
  if (q) ask(q);
})();
