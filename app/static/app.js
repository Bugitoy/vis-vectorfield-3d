import { LinkedCamera, MeshView, VIEWS, parseMesh } from "./viewer.js";

// ---------------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------------
const $ = (s, r = document) => r.querySelector(s);
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style") e.style.cssText = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) e.append(kid.nodeType ? kid : String(kid));
  return e;
}
async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const MODEL_ORDER = ["tripo", "meshy", "trellis2", "hunyuan3d"];
const TAG_ORDER = ["baseline", "multiview", "noclutter", "flat", "cleaned", "settings", "seeds"];
const modelColor = (m) => `var(--${MODEL_ORDER.includes(m) ? m : "ink3"})`;
const LEVEL = {
  pass: ["pass", "P", "Pass"], degraded: ["degraded", "D", "Degraded"], broken: ["broken", "B", "Broken"],
  "": ["na", "–", "Not applicable"], "n/a": ["na", "–", "Not applicable"], "not judged": ["nj", "?", "Not judged yet"],
};
function levelChip(level, tip, seeds) {
  const [cls, letter, name] = LEVEL[level] || ["nj", "?", level || "—"];
  const chip = h("span", { class: `lv ${cls}`, "data-tip": `${name}${tip ? "\n" + tip : ""}` }, letter);
  if (seeds && seeds.includes("/")) {
    const short = seeds.split("/").map((s) => (LEVEL[s] || ["", "?"])[1]).join("/");
    return h("span", {}, chip, h("span", { class: "seedb", "data-tip": `Seeds 42/43/44 (or Meshy runs 1/2/3): ${seeds}` }, `(${short})`));
  }
  return chip;
}
function fmt(v, pattern) {
  if (v === null || v === undefined) return "–";
  const m = /\{:\.(\d)f\}(.*)/.exec(pattern);
  return m ? v.toFixed(+m[1]) + m[2] : String(v);
}
function runVariant(run) {
  const s = /_s(\d+)$/.exec(run.label), r = /_r(\d+)$/.exec(run.label);
  if (run.tag === "baseline") return "single view";
  if (run.tag === "seeds") return s ? `seed ${s[1]}` : r ? `run ${r[1]}` : run.label;
  if (run.label.endsWith("_unswapped")) return "four views, left/right not swapped";
  const base = (META.tag_txt[run.tag] || run.tag).toLowerCase();
  return s ? `${base}, seed ${s[1]}` : base;
}
const runName = (run) => `${META.model_txt[run.model] || run.model} · ${runVariant(run)}`;

// tooltip for every [data-tip]
const tip = $("#tip");
document.addEventListener("mouseover", (ev) => {
  const t = ev.target.closest("[data-tip]");
  if (!t) return;
  tip.textContent = "";
  t.getAttribute("data-tip").split("\n").forEach((line, i) => tip.append(i ? h("div", {}, line) : h("b", {}, line)));
  tip.hidden = false;
});
document.addEventListener("mousemove", (ev) => {
  if (tip.hidden) return;
  const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = ev.clientY + 16 + tip.offsetHeight > window.innerHeight ? ev.clientY - tip.offsetHeight - 10 : ev.clientY + 16;
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
});
document.addEventListener("mouseout", (ev) => { if (ev.target.closest("[data-tip]")) tip.hidden = true; });

function showImage(src) {
  $("#overlay-img").src = src;
  $("#overlay").hidden = false;
}
$("#overlay-close").addEventListener("click", () => { $("#overlay").hidden = true; });
$("#overlay").addEventListener("click", (ev) => { if (ev.target.id === "overlay") $("#overlay").hidden = true; });
document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") $("#overlay").hidden = true; });

// ---------------------------------------------------------------------------------------------------
// tabs (state in the URL hash: #search, #inspect/<case>, #tasks)
// ---------------------------------------------------------------------------------------------------
let META = null;
const inited = {};
function route() {
  const [tab, arg] = (location.hash.slice(1) || "search").split("/");
  const name = ["search", "inspect", "tasks"].includes(tab) ? tab : "search";
  for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-selected", b.dataset.tab === name);
  for (const p of document.querySelectorAll(".panel")) p.hidden = p.id !== `panel-${name}`;
  if (name === "search") initSearch();
  if (name === "inspect") initInspect().then(() => arg && arg !== Inspect.caseId && openCase(decodeURIComponent(arg)));
  if (name === "tasks") initTasks();
}
for (const b of document.querySelectorAll(".tabs button")) {
  b.addEventListener("click", () => {
    const t = b.dataset.tab;
    location.hash = t === "inspect" && Inspect.caseId ? `inspect/${Inspect.caseId}` : t;
  });
}
window.addEventListener("hashchange", route);

// ---------------------------------------------------------------------------------------------------
// 1. figure search
// ---------------------------------------------------------------------------------------------------
const Search = { mode: null, id: null, token: null, text: null, query: null, preview: null, seq: 0 };
const ENC = [
  ["dinov2", "DINOv2", "visual structure (self-supervised)"],
  ["siglip2", "SigLIP 2", "image–text model; also reads text in figures"],
  ["hybrid", "Hybrid", ""],
];
const TASK_BADGES = [["cp", "Critical point"], ["adv", "Advection"], ["swirl", "Swirl"], ["speed", "Speed (keyed)"], ["depth", "3D depth"]];

function initSearch() {
  if (inited.search) return;
  inited.search = true;
  const alpha = $("#alpha"), out = $("#alpha-out");
  let t = 0;
  alpha.addEventListener("input", () => {
    out.value = (+alpha.value).toFixed(2);
    clearTimeout(t);
    t = setTimeout(() => { if (Search.mode === "figure" || Search.mode === "upload") runSearch(); else renderNotes(); }, 180);
  });
  $("#k").addEventListener("change", () => Search.mode && runSearch());
  $("#same-paper").addEventListener("change", () => Search.mode === "figure" && runSearch());
  $("#text-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const q = $("#text-q").value.trim();
    if (q) { Object.assign(Search, { mode: "text", text: q }); runSearch(); }
  });
  $("#id-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const q = $("#id-q").value.trim();
    if (q) figureQuery(q);
  });
  $("#random").addEventListener("click", async () => {
    try { figureQuery((await api("/api/search/random")).id); } catch (e) { status(e.message, true); }
  });
  $("#upload").addEventListener("change", (ev) => {
    const f = ev.target.files[0];
    if (!f) return;
    if (Search.preview) URL.revokeObjectURL(Search.preview);
    Object.assign(Search, { mode: "upload", file: f, token: null, preview: URL.createObjectURL(f) });
    ev.target.value = "";
    runSearch();
  });
  status("Loading the VIS30K index…");
  api("/api/search/presets").then((list) => {
    status("");
    const strip = $("#presets");
    for (const p of list) {
      strip.append(h("button", { title: `${p.case_id}: ${p.title}`, onclick: () => figureQuery(p.image_id) },
        h("img", { src: `/api/thumb?id=${p.image_id}&size=200`, alt: p.case_id, loading: "lazy" }),
        h("span", {}, p.case_id.replace(/^real_/, ""))));
    }
    if (!Search.mode && list.length) figureQuery(list[0].image_id);
  }).catch((e) => status(`Search unavailable: ${e.message}`, true));
}

function status(msg, err = false) {
  const s = $("#search-status");
  s.textContent = msg;
  s.classList.toggle("err", err);
}

function figureQuery(id) {
  Object.assign(Search, { mode: "figure", id });
  $("#id-q").value = id;
  runSearch();
}

async function runSearch() {
  const k = $("#k").value, alpha = $("#alpha").value, seq = ++Search.seq;
  try {
    let res;
    if (Search.mode === "figure") {
      status("Searching…");
      res = await api(`/api/search/figure?id=${encodeURIComponent(Search.id)}&k=${k}&alpha=${alpha}&same_paper=${$("#same-paper").checked ? 1 : 0}`);
      Search.query = res.query;
    } else if (Search.mode === "upload") {
      if (Search.token) {
        try { res = await api(`/api/search/token?token=${Search.token}&k=${k}&alpha=${alpha}`); } catch { Search.token = null; }
      }
      if (!res) {
        status("Embedding the image (the first image or text query loads both encoders, ~20 s)…");
        res = await api(`/api/search/upload?k=${k}&alpha=${alpha}`, { method: "POST", body: Search.file, headers: { "Content-Type": Search.file.type || "application/octet-stream" } });
        Search.token = res.token;
      }
      Search.query = null;
    } else if (Search.mode === "text") {
      status("Encoding the text (the first text query loads SigLIP 2, ~15 s)…");
      res = await api(`/api/search/text?k=${k}`, { method: "POST", body: JSON.stringify({ text: Search.text }), headers: { "Content-Type": "application/json" } });
      Search.query = null;
    }
    if (seq !== Search.seq) return;
    status("");
    renderQuery();
    renderResults(res.results);
  } catch (e) {
    if (seq === Search.seq) status(e.message, true);
  }
}

function badges(meta, query) {
  const qEnc = new Set(query ? query.encodings : []);
  const qT = query && query.tasks && query.tasks.vf ? query.tasks : null;
  const out = [];
  for (const e of meta.encodings) out.push(h("span", { class: `badge${qEnc.has(e) ? " match" : ""}`, "data-tip": "VIS30K encoding label" + (qEnc.has(e) ? "\nshared with the query" : "") }, e));
  for (const d of meta.dims) out.push(h("span", { class: "badge", "data-tip": "VIS30K dimension label" }, d));
  if (meta.tasks) {
    if (!meta.tasks.vf) out.push(h("span", { class: "badge", "data-tip": "Labelled: not a vector-field figure (tensor, scalar, diagram, photo…)" }, "not a vector field"));
    for (const [key, name] of TASK_BADGES) {
      if (meta.tasks.vf && meta.tasks[key]) {
        const m = qT && qT[key];
        out.push(h("span", { class: `badge task${m ? " match" : ""}`, "data-tip": `A viewer could attempt: ${name}${m ? "\nthe query supports it too" : ""}` }, name));
      }
    }
  } else if (meta.tasks === null) {
    out.push(h("span", { class: "badge miss", "data-tip": "Viewer tasks are labelled only for the 367 figures of the curation pool" }, "tasks not labelled"));
  }
  return h("div", { class: "badges" }, out);
}

function renderQuery() {
  const box = $("#query");
  box.textContent = "";
  if (Search.mode === "figure" && Search.query) {
    const q = Search.query;
    box.append(
      h("img", { src: `/api/thumb?id=${q.image_id}&size=480`, alt: q.image_id, onclick: () => showImage(`/api/thumb?id=${q.image_id}&size=1024`), style: "cursor:zoom-in" }),
      h("div", { class: "meta" },
        h("div", { class: "t" }, q.title),
        h("div", {}, `${q.image_id} · ${q.venue} ${q.year}${q.flow_paper ? " · flow / vector-field paper" : ""}`),
        h("div", { style: "margin:6px 0 4px;color:var(--ink2);font-size:12.5px" }, "Query figure. Badges on the results are highlighted where they match these:"),
        badges(q, null)));
  } else if (Search.mode === "upload") {
    box.append(h("img", { src: Search.preview, alt: "uploaded query" }),
      h("div", { class: "meta" }, h("div", { class: "t" }, "Uploaded image"), h("div", {}, Search.file ? Search.file.name : "")));
  } else if (Search.mode === "text") {
    box.append(h("div", { class: "meta" }, h("div", { class: "t" }, `“${Search.text}”`),
      h("div", {}, "Text query, matched against SigLIP 2's image embeddings.")));
  }
}

function overlapNote(list) {
  const q = Search.query;
  if (!q || !list || !list.length) return "";
  const parts = [];
  if (q.encodings.length) {
    const n = list.filter((r) => r.encodings.some((e) => q.encodings.includes(e))).length;
    const lab = list.filter((r) => r.encodings.length).length;
    parts.push(`shared encoding label ${n} of ${lab} labelled`);
  }
  if (q.tasks && q.tasks.vf) {
    const qs = TASK_BADGES.map(([k]) => k).filter((k) => q.tasks[k]);
    const lab = list.filter((r) => r.tasks);
    if (lab.length && qs.length) {
      const j = lab.map((r) => {
        const rs = TASK_BADGES.map(([k]) => k).filter((k) => r.tasks.vf && r.tasks[k]);
        const inter = qs.filter((k) => rs.includes(k)).length, uni = new Set([...qs, ...rs]).size;
        return uni ? inter / uni : 1;
      });
      parts.push(`task-set overlap ${(j.reduce((a, b) => a + b, 0) / j.length).toFixed(2)} over ${lab.length} task-labelled`);
    }
  }
  return parts.join(" · ");
}

function renderNotes() {
  const a = (+$("#alpha").value).toFixed(2);
  const n = $("#results .col.hybrid .colnote");
  if (n && Search.mode !== "text") n.textContent = `α = ${a}: α·DINOv2 + (1 − α)·SigLIP 2`;
}

function renderResults(results) {
  const box = $("#results");
  box.textContent = "";
  for (const [key, name, note] of ENC) {
    const list = results[key];
    const col = h("div", { class: `col ${key}` },
      h("h4", {}, h("span", { class: "dot", style: `background:var(--${key})` }), name),
      h("div", { class: "colnote" }, key === "hybrid" ? `α = ${(+$("#alpha").value).toFixed(2)}: α·DINOv2 + (1 − α)·SigLIP 2` : note));
    if (!list) {
      col.append(h("div", { class: "colnote" }, key === "dinov2" ? "DINOv2 has no text encoder: text queries use SigLIP 2 only." : "Needs both encoders: not available for a text query."));
    } else {
      const ov = overlapNote(list);
      if (ov) col.append(h("div", { class: "colnote", "data-tip": "Over these results, against the query's labels" }, ov));
      col.append(h("div", { class: "cards" }, list.map((r, i) => h("div", { class: "card", onclick: () => { figureQuery(r.image_id); window.scrollTo({ top: 0, behavior: "smooth" }); }, "data-tip": `${r.title}\n${r.image_id} · ${r.venue} ${r.year} · cosine ${r.score.toFixed(3)}\nClick to search from this figure` },
        h("img", { src: `/api/thumb?id=${r.image_id}&size=320`, alt: r.image_id, loading: "lazy" }),
        h("div", { class: "body" },
          h("div", {}, `#${i + 1} · ${r.score.toFixed(3)} · ${r.venue} ${r.year}`),
          h("div", { class: "title" }, r.title),
          badges(r, Search.query))))));
    }
    box.append(col);
  }
}

// ---------------------------------------------------------------------------------------------------
// 2. 3D inspector
// ---------------------------------------------------------------------------------------------------
const Inspect = { caseId: null, detail: null, selected: new Set(), camera: new LinkedCamera(), views: [], meshes: new Map(), spin: 0 };
const MAX_SHOWN = 5;

async function initInspect() {
  if (inited.inspect) return inited.inspect;
  inited.inspect = (async () => {
    const cases = await api("/api/cases");
    const list = $("#case-list");
    const render = () => {
      const f = $("#case-filter").value.toLowerCase();
      list.textContent = "";
      for (const [kind, label] of [["synthetic", "Synthetic scenes (ground truth known)"], ["real", "Real VIS30K figures"]]) {
        const rows = cases.filter((c) => c.kind === kind && (!f || `${c.case_id} ${c.title}`.toLowerCase().includes(f)));
        if (!rows.length) continue;
        list.append(h("div", { class: "grp" }, label));
        for (const c of rows) {
          list.append(h("button", {
            class: `${c.case_id === Inspect.caseId ? "on" : ""} ${c.n_runs ? "" : "empty"}`, "data-case": c.case_id,
            onclick: () => { location.hash = `inspect/${c.case_id}`; },
          }, h("div", {}, c.title), h("div", { class: "n" }, `${c.case_id} · ${c.n_runs ? `${c.n_runs} run${c.n_runs > 1 ? "s" : ""}` : "not reconstructed yet"}`)));
        }
      }
    };
    $("#case-filter").addEventListener("input", render);
    Inspect.renderList = render;
    render();
    const seg = $("#view-buttons");
    for (const v of VIEWS) seg.append(h("button", { onclick: () => Inspect.camera.set(v.az, v.el) }, v.name));
    $("#spin").addEventListener("change", (ev) => {
      cancelAnimationFrame(Inspect.spin);
      if (!ev.target.checked) return;
      const step = () => { Inspect.camera.orbit(0.35, 0); Inspect.spin = requestAnimationFrame(step); };
      step();
    });
    if (!location.hash.split("/")[1]) openCase(cases.find((c) => c.n_runs >= 4)?.case_id || cases[0].case_id);
  })();
  return inited.inspect;
}

async function openCase(cid) {
  Inspect.caseId = cid;
  if (location.hash !== `#inspect/${cid}`) history.replaceState(null, "", `#inspect/${cid}`);
  Inspect.renderList && Inspect.renderList();
  const d = await api(`/api/case?case=${encodeURIComponent(cid)}`);
  if (Inspect.caseId !== cid) return;
  Inspect.detail = d;
  const base = d.runs.filter((r) => r.tag === "baseline").sort((a, b) => MODEL_ORDER.indexOf(a.model) - MODEL_ORDER.indexOf(b.model));
  Inspect.selected = new Set((base.length ? base : d.runs).slice(0, 4).map((r) => r.run_id));
  renderCaseHead();
  renderRunTable();
  renderViewers();
  renderTaskText();
}

function renderCaseHead() {
  const d = Inspect.detail;
  const head = $("#case-head");
  head.textContent = "";
  const info = [d.encoding && `Encoding: ${d.encoding}`, d.clutter && `Clutter: ${d.clutter}`].filter(Boolean).join(" · ");
  head.append(
    h("img", { src: `/api/input?case=${d.case_id}`, alt: "input figure", "data-tip": "The single input image the generators saw (click to enlarge)", onclick: () => showImage(`/api/input?case=${d.case_id}`) }),
    h("div", {},
      h("h2", {}, d.title),
      h("div", { class: "id" }, `${d.case_id} · ${d.kind === "synthetic" ? "synthetic VTK scene" : "real VIS30K figure (no ground truth: runs are aligned to the input view; metrics that need a ground truth are blank, and DINOv2 front compares with the input image)"}`),
      info ? h("p", {}, info) : null,
      d.notes ? h("p", {}, d.notes) : null,
      d.sheets.length ? h("div", { class: "links" }, h("span", { class: "hint", style: "margin:0" }, "Evaluation render sheets:"),
        d.sheets.map((t) => h("button", { class: "secondary", onclick: () => showImage(`/api/sheet?case=${d.case_id}&tag=${t}`) }, META.tag_txt[t]))) : null,
      d.runs.length ? null : h("p", {}, "No reconstruction of this figure yet (it waits on the paid runs of option (b)).")));
}

function renderRunTable() {
  const d = Inspect.detail;
  const box = $("#run-table");
  box.textContent = "";
  if (!d.runs.length) return;
  const runs = [...d.runs].sort((a, b) => TAG_ORDER.indexOf(a.tag) - TAG_ORDER.indexOf(b.tag) || MODEL_ORDER.indexOf(a.model) - MODEL_ORDER.indexOf(b.model) || a.label.localeCompare(b.label));
  const thead = h("tr", {}, h("th", {}, "3D"), h("th", {}, "Run"),
    META.metrics.map((m) => h("th", { class: "num" }, m.label)), META.tasks.map((t) => h("th", {}, META.task_txt[t])));
  const rows = runs.map((r) => {
    const cb = h("input", { type: "checkbox", "aria-label": `show ${runName(r)} in 3D` });
    cb.checked = Inspect.selected.has(r.run_id);
    cb.addEventListener("change", () => {
      if (cb.checked) {
        if (Inspect.selected.size >= MAX_SHOWN) { cb.checked = false; return alert(`Show at most ${MAX_SHOWN} runs at a time.`); }
        Inspect.selected.add(r.run_id);
      } else Inspect.selected.delete(r.run_id);
      renderViewers();
    });
    const metrics = META.metrics.map((m) => {
      let v = fmt(r.metrics[m.key], m.fmt);
      if (m.key === "n_components" && r.metrics.gt_n_components) v += ` / ${r.metrics.gt_n_components}`;
      return h("td", { class: "num" }, v);
    });
    const levels = META.tasks.map((t) => {
      const c = r.levels[t];
      return h("td", {}, c ? levelChip(c.level, c.why) : h("span", { class: "lv nj", "data-tip": "Not in the task matrix" }, "·"));
    });
    const inp = r.own_input ? h("button", { class: "secondary mini", "data-tip": "The input image this run was given (it differs from the figure above)",
      onclick: () => showImage(`/api/input?case=${d.case_id}&run=${encodeURIComponent(r.run_id)}`) }, "input") : null;
    return h("tr", {}, h("td", {}, cb), h("td", {}, h("span", { class: "dot", style: `background:${modelColor(r.model)};margin-right:6px` }), runName(r), inp), metrics, levels);
  });
  box.append(h("table", {}, h("thead", {}, thead), h("tbody", {}, rows)));
}

function renderTaskText() {
  const d = Inspect.detail;
  const box = $("#task-text");
  box.textContent = "";
  const entries = Object.entries(d.tasks_text || {});
  box.hidden = !entries.length;
  if (!entries.length) return;
  box.append(h("summary", {}, "What each viewer task asks on this scene (from the ground truth)"),
    h("dl", {}, entries.map(([k, v]) => [h("dt", {}, META.task_txt[k] || k), h("dd", {}, v)])));
}

async function loadMesh(cid, run) {
  const key = `${cid}/${run}`;
  if (Inspect.meshes.has(key)) return Inspect.meshes.get(key);
  const p = fetch(`/api/mesh?case=${encodeURIComponent(cid)}&run=${encodeURIComponent(run)}`).then(async (r) => {
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
    return parseMesh(await r.arrayBuffer());
  });
  Inspect.meshes.set(key, p);
  p.catch(() => Inspect.meshes.delete(key));
  while (Inspect.meshes.size > 14) Inspect.meshes.delete(Inspect.meshes.keys().next().value);
  return p;
}

function renderViewers() {
  const d = Inspect.detail;
  for (const v of Inspect.views) v.dispose();
  Inspect.views = [];
  const box = $("#viewers");
  box.textContent = "";
  const tiles = [];
  if (d.has_gt) tiles.push({ run: "gt", name: "Ground truth (VTK)", color: "var(--ink)", info: "" });
  else box.append(h("div", { class: "vtile" }, h("div", { class: "vhead" }, h("b", {}, "Input figure (2D image)"), h("span", { class: "m", "data-tip": "Real figures have no 3D ground truth, so this tile is the flat input image; the reconstructions next to it rotate" }, "no 3D ground truth")),
    h("img", { src: `/api/input?case=${d.case_id}`, alt: "input", style: "width:100%;aspect-ratio:1/1;object-fit:contain;display:block" })));
  for (const r of d.runs) {
    if (!Inspect.selected.has(r.run_id)) continue;
    const t = r.metrics.thickness_vs_gt, p = r.metrics.n_components;
    tiles.push({ run: r.run_id, name: runName(r), color: modelColor(r.model),
      info: [t !== null ? `${t.toFixed(2)}x thick` : null, p !== null ? `${p} piece${p === 1 ? "" : "s"}` : null].filter(Boolean).join(" · ") });
  }
  for (const t of tiles) {
    const canvas = h("canvas", { "aria-label": `3D view: ${t.name}` });
    const msg = h("div", { class: "msg" }, t.run === "gt" ? "Loading…" : "Preparing mesh… the first view of a large mesh is decimated once (up to ~20 s), then cached.");
    box.append(h("div", { class: "vtile" }, h("div", { class: "vhead" }, h("span", { class: "dot", style: `background:${t.color}` }), h("b", {}, t.name), h("span", { class: "m" }, t.info)), canvas, msg));
    let view;
    try { view = new MeshView(canvas, Inspect.camera); } catch (e) { msg.textContent = e.message; continue; }
    Inspect.views.push(view);
    const cid = d.case_id;
    loadMesh(cid, t.run).then((m) => {
      if (Inspect.caseId !== cid || !Inspect.views.includes(view)) return;
      view.setMesh(m);
      msg.remove();
    }).catch((e) => { msg.textContent = `Could not load: ${e.message}`; });
  }
}

// ---------------------------------------------------------------------------------------------------
// 3. tasks & failures
// ---------------------------------------------------------------------------------------------------
const Tasks = { data: null };
async function initTasks() {
  if (inited.tasks) return;
  inited.tasks = true;
  Tasks.data = await api("/api/tasks");
  const rows = Tasks.data.rows;
  const tags = TAG_ORDER.filter((t) => rows.some((r) => r.tag === t));
  const sel = $("#f-tag");
  sel.append(h("option", { value: "" }, "all variants"), ...tags.map((t) => h("option", { value: t }, META.tag_txt[t] || t)));
  sel.value = "baseline";
  const models = MODEL_ORDER.filter((m) => rows.some((r) => r.model === m));
  $("#f-models").append(...models.map((m) => {
    const cb = h("input", { type: "checkbox", value: m });
    cb.checked = true;
    cb.addEventListener("change", renderTasks);
    return h("label", {}, cb, h("span", { class: "dot", style: `background:${modelColor(m)}` }), META.model_txt[m]);
  }));
  for (const id of ["#f-kind", "#f-tag", "#f-level"]) $(id).addEventListener("change", renderTasks);
  $("#f-text").addEventListener("input", renderTasks);
  renderTasks();
  renderFailures();
}

function renderTasks() {
  const { rows, cases } = Tasks.data;
  const kind = $("#f-kind").value, tag = $("#f-tag").value, lvl = $("#f-level").value, text = $("#f-text").value.toLowerCase();
  const models = new Set([...document.querySelectorAll("#f-models input:checked")].map((c) => c.value));
  const groups = new Map();
  for (const r of rows) {
    if ((kind && r.kind !== kind) || (tag && r.tag !== tag) || !models.has(r.model)) continue;
    if (text && !`${r.case_id} ${cases[r.case_id] || ""}`.toLowerCase().includes(text)) continue;
    const key = `${r.case_id}|${r.tag}|${r.label}`;
    if (!groups.has(key)) groups.set(key, { case_id: r.case_id, tag: r.tag, label: r.label, model: r.model, cells: {} });
    groups.get(key).cells[r.task] = r;
  }
  let runs = [...groups.values()];
  if (lvl) runs = runs.filter((g) => Object.values(g.cells).some((c) => (lvl === "broken" ? c.level === "broken" : ["degraded", "broken"].includes(c.level))));
  const caseOrder = Object.keys(cases);
  runs.sort((a, b) => caseOrder.indexOf(a.case_id) - caseOrder.indexOf(b.case_id) || TAG_ORDER.indexOf(a.tag) - TAG_ORDER.indexOf(b.tag) || MODEL_ORDER.indexOf(a.model) - MODEL_ORDER.indexOf(b.model) || a.label.localeCompare(b.label));

  // summary per model
  const sum = $("#task-summary");
  sum.textContent = "";
  for (const m of MODEL_ORDER.filter((x) => models.has(x))) {
    const cells = runs.filter((g) => g.model === m).flatMap((g) => Object.values(g.cells));
    const n = { pass: 0, degraded: 0, broken: 0 };
    for (const c of cells) if (c.level in n) n[c.level]++;
    const tot = n.pass + n.degraded + n.broken;
    if (!tot) continue;
    sum.append(h("div", { class: "sumcard" },
      h("div", { class: "h" }, h("span", { class: "dot", style: `background:${modelColor(m)}` }), META.model_txt[m],
        h("span", { class: "hint", style: "margin-left:auto" }, `${runs.filter((g) => g.model === m).length} runs`)),
      h("div", { class: "bar", "data-tip": `${META.model_txt[m]}: ${n.pass} Pass, ${n.degraded} Degraded, ${n.broken} Broken of ${tot} applicable cells` },
        ["pass", "degraded", "broken"].filter((k) => n[k]).map((k) => h("span", { style: `width:${(100 * n[k]) / tot}%;background:var(--${k})` }))),
      h("div", { class: "nums" }, `Pass ${n.pass} · Degraded ${n.degraded} · Broken ${n.broken}  (${tot} cells)`)));
  }

  const box = $("#task-matrix");
  box.textContent = "";
  if (!runs.length) { box.append(h("div", { style: "padding:14px;color:var(--ink2)" }, "No runs match these filters.")); return; }
  const body = [];
  let last = null;
  for (const g of runs) {
    if (g.case_id !== last) {
      last = g.case_id;
      body.push(h("tr", { class: "grp" }, h("td", { colspan: META.tasks.length + 1 },
        h("a", { href: `#inspect/${g.case_id}`, "data-tip": "Open in the 3D inspector" }, cases[g.case_id] || g.case_id),
        h("span", { class: "hint" }, g.case_id))));
    }
    const run = { tag: g.tag, label: g.label, model: g.model };
    body.push(h("tr", {}, h("td", {}, h("span", { class: "dot", style: `background:${modelColor(g.model)};margin-right:6px` }), runName(run)),
      META.tasks.map((t) => {
        const c = g.cells[t];
        if (!c) return h("td", {}, "");
        const why = [c.basis && `Basis: ${c.basis}`, c.reason, c.evidence && c.evidence !== c.reason ? c.evidence : ""].filter(Boolean).join("\n");
        return h("td", {}, levelChip(c.level, why, c.seed_levels));
      })));
  }
  box.append(h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Case / run"), META.tasks.map((t) => h("th", {}, META.task_txt[t])))), h("tbody", {}, body)));
}

const RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"];
function renderFailures() {
  const f = Tasks.data.failures;
  const box = $("#failure-table");
  if (!f.length) { box.append(h("div", { style: "padding:14px" }, "results/failure_task_impact.csv not found: run src.tasks.failure_impact.")); return; }
  const modes = [...new Map(f.map((r) => [r.mode, r])).values()];
  const body = modes.map((m) => h("tr", {},
    h("td", {}, `${m.mode_label} `, h("span", { class: "hint", style: "margin:0" }, `(${m.runs_with_mode} run${m.runs_with_mode === 1 ? "" : "s"})`)),
    META.tasks.map((t) => {
      const c = f.find((r) => r.mode === m.mode && r.task === t);
      if (!c || !c.cells) return h("td", { class: "fcell", style: "background:#f4f4f4;color:var(--ink3)" }, "–");
      const s = +c.severity, bg = RAMP[Math.min(RAMP.length - 1, Math.round(s * (RAMP.length - 1)))];
      const rub = c.set_by_rubric === true || c.set_by_rubric === "True";
      return h("td", { class: `fcell${rub ? " rub" : ""}`, style: `background:${bg};color:${s > 0.6 ? "#fff" : "var(--ink)"};font-weight:${rub ? 400 : 600}`,
        "data-tip": `${m.mode_label} × ${META.task_txt[t]}\n${c.pass} Pass, ${c.degraded} Degraded, ${c.broken} Broken over ${c.cells} cells; mean severity ${s.toFixed(2)}${rub ? "\n† set or capped by the rubric from the same measurement" : ""}` },
        `${c.pass}/${c.degraded}/${c.broken}${rub ? " †" : ""}`);
    })));
  box.append(h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Failure (measured)"), META.tasks.map((t) => h("th", { style: "text-align:center" }, META.task_txt[t])))), h("tbody", {}, body)),
    h("div", { class: "hint", style: "padding:6px 8px" }, "Each cell: Pass / Degraded / Broken counts of that task over the runs showing the failure; darker = more severe on average."));
}

// ---------------------------------------------------------------------------------------------------
api("/api/meta").then((m) => { META = m; route(); });
