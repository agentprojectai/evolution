/* Evolution sandbox observer.
   Polls the world state every few seconds (live server: /api/state;
   GitHub Pages / static: dashboard_data.json committed by the 20-shard
   Actions aggregator after every run) and animates what changed.
   In live-server mode the controls also step the real simulation. */
"use strict";
const STAGE_NAMES = ["0 · Reflex cell", "1 · Associative learner", "2 · Remembering forager",
  "3 · Planner", "4 · Symbolic thinker", "5 · Linguistic / code-capable", "6 · Agentic coder"];
const STAGE_TILES = ["Reflex", "Associative", "Remembering", "Planner", "Symbolic", "Code-capable", "Agentic coder"];
const STAGE_COLORS = ["#6e7f99", "#93a5bd", "#4aa8ff", "#3fb950", "#8ee06a", "#e3b341", "#ff9de2"];
const SURVIVAL_GENES = new Set(["metabolism", "robustness", "fertility", "curiosity"]);
const STAGE_PLAIN = [
  "reacts blindly to whatever it bumps into — no memory at all",
  "can learn simple associations: 'this smell usually means food'",
  "remembers good feeding spots and goes back to them",
  "can plan several steps ahead, like solving a maze",
  "understands patterns and rules (sequences, sums)",
  "has evolved enough language-like machinery to write working programs",
  "top level: plans, uses tools, and writes correct code to earn energy"];
const GENE_ORDER = ["perception", "learning", "memory", "planning", "abstraction", "language",
  "code", "tool_use", "metabolism", "sociality", "curiosity", "robustness", "fertility"];
const SPEEDS = [1700, 950, 480, 200];
const POLL_MS = 10000;

let DATA = null, LIVE = false, lastFetchAt = 0, lastGen = -1, lastGenChangeAt = Date.now();
let WORKING_SRC = null;  // remembered data URL — one probe, then straight to it
let selectedId = null, highlightStage = -1, colorMode = "stage";
let playing = false, playTimer = null;
let ANIM = null;              // {t0, dur, from:Map(id->{x,y})}
const $ = id => document.getElementById(id);
const worldCanvas = $("world"), wctx = worldCanvas.getContext("2d");
const chartCanvas = $("chart"), cctx = chartCanvas.getContext("2d");

/* ------------------------------------------------------------ stage tiles */
(function buildStageTiles() {
  const wrap = $("stageTiles");
  const all = document.createElement("button");
  all.className = "tile selected"; all.dataset.stage = "-1";
  all.innerHTML = `<span class="swdot" style="background:#e6edf3"></span>All stages`;
  all.addEventListener("click", () => setHighlight(-1));
  wrap.appendChild(all);
  STAGE_TILES.forEach((name, i) => {
    const b = document.createElement("button");
    b.className = "tile"; b.dataset.stage = String(i);
    b.innerHTML = `<span class="swdot" style="background:${STAGE_COLORS[i]}"></span>${name}`;
    b.addEventListener("click", () => setHighlight(i));
    wrap.appendChild(b);
  });
})();
function setHighlight(i) {
  highlightStage = i;
  document.querySelectorAll("#stageTiles .tile").forEach(t =>
    t.classList.toggle("selected", parseInt(t.dataset.stage, 10) === i));
  drawWorld(1);
}
document.querySelectorAll(".color-tile").forEach(t =>
  t.addEventListener("click", () => {
    colorMode = t.dataset.mode;
    document.querySelectorAll(".color-tile").forEach(x => x.classList.toggle("selected", x === t));
    drawWorld(1);
  }));

/* ------------------------------------------------------------------ polling */
async function fetchData() {
  // On Cloudflare Pages (*.pages.dev / *.workers.dev) there is no /api —
  // go straight to the static snapshot.  Locally (localhost / preview
  // sandbox host) the live server API answers first.
  const host = location.hostname || "";
  const onCloudflare = host.endsWith("pages.dev") || host.endsWith("workers.dev");
  const ordered = onCloudflare
    ? ["dashboard_data.json", "../world/dashboard_data.json", "world/dashboard_data.json"]
    : ["/api/state", "dashboard_data.json", "world/dashboard_data.json", "../world/dashboard_data.json"];
  const tries = WORKING_SRC ? [WORKING_SRC, ...ordered] : ordered;
  for (const base of tries) {
    try {
      const sep = base.includes("?") ? "&" : "?";
      const r = await fetch(base + sep + "t=" + Date.now(), {cache: "no-store"});
      if (r.ok) {
        const fresh = await r.json();
        if (!fresh || !Array.isArray(fresh.organisms)) continue;
        WORKING_SRC = base;              // remember: zero probing next poll
        LIVE = base.startsWith("/api");
        return fresh;
      }
    } catch (e) { /* next */ }
  }
  return null;
}

async function pollOnce() {
  if (document.hidden) return;           // tab hidden -> total silence
  const fresh = await fetchData();
  if (!fresh) {
    $("liveDot").classList.remove("on");
    $("pollStatus").textContent = "no world data reachable — retrying… (run server.py locally, or wait for the next Actions snapshot on Pages)";
    return;
  }
  lastFetchAt = Date.now();
  const genChanged = fresh.generation !== lastGen;
  if (genChanged) lastGenChangeAt = Date.now();
  if (genChanged && DATA) startAnim(DATA.organisms, fresh.organisms);
  DATA = fresh;
  if (genChanged) { lastGen = fresh.generation; }
  $("liveDot").classList.add("on");
  render();
}

function startAnim(prevOrgs, nextOrgs) {
  const from = new Map();
  for (const o of prevOrgs || []) from.set(o.id, {x: o.x, y: o.y});
  ANIM = {t0: performance.now(), dur: 750, from};
  requestAnimationFrame(drawLoop);
}
function animPos(o, now) {
  if (!ANIM) return {x: o.x, y: o.y};
  const t = Math.min(1, (now - ANIM.t0) / ANIM.dur);
  const e = 1 - Math.pow(1 - t, 3);
  const f = ANIM.from.get(o.id);
  if (!f) return {x: o.x, y: o.y};
  return {x: f.x + (o.x - f.x) * e, y: f.y + (o.y - f.y) * e};
}

/* ------------------------------------------------------------------ drawing */
function orgColor(o) {
  if (colorMode === "lineage") return `hsl(${o.hue || 180} 70% 62%)`;
  if (colorMode === "intelligence") {
    const t = Math.min(1, o.intelligence || 0);
    return `hsl(${210 - t * 165} 85% ${45 + t * 20}%)`;
  }
  return STAGE_COLORS[o.stage] || "#888";
}

function drawWorld(now) {
  const W = worldCanvas.width, H = worldCanvas.height;
  wctx.fillStyle = "#05070b"; wctx.fillRect(0, 0, W, H);
  if (!DATA) {
    wctx.fillStyle = "#9aa7b4"; wctx.font = "20px system-ui";
    wctx.fillText("waiting for world data…", 30, 60);
    return;
  }
  const grid = (DATA.config && DATA.config.grid_size) || 48;
  const cell = Math.min(W, H) / grid;
  const ox = (W - cell * grid) / 2, oy = (H - cell * grid) / 2;
  // ground
  wctx.fillStyle = "#0a0f16"; wctx.fillRect(ox, oy, cell * grid, cell * grid);
  wctx.strokeStyle = "rgba(90,120,160,.15)"; wctx.lineWidth = 1;
  wctx.beginPath();
  for (let i = 0; i <= grid; i += 4) {
    wctx.moveTo(ox + i * cell, oy); wctx.lineTo(ox + i * cell, oy + grid * cell);
    wctx.moveTo(ox, oy + i * cell); wctx.lineTo(ox + grid * cell, oy + i * cell);
  }
  wctx.stroke();
  // resources
  for (const r of DATA.resources || []) {
    const x = ox + (r.x + .5) * cell, y = oy + (r.y + .5) * cell;
    if (r.kind === "toxin") {
      wctx.strokeStyle = "#ff6b6b"; wctx.lineWidth = 1.8;
      wctx.beginPath();
      wctx.moveTo(x - 3.4, y - 3.4); wctx.lineTo(x + 3.4, y + 3.4);
      wctx.moveTo(x + 3.4, y - 3.4); wctx.lineTo(x - 3.4, y + 3.4);
      wctx.stroke();
    } else {
      wctx.fillStyle = r.kind === "rich" ? "#ffe066" : "#2ea86a";
      wctx.beginPath(); wctx.arc(x, y, r.kind === "rich" ? 2.8 : 2.1, 0, 7); wctx.fill();
    }
  }
  const dimBelow = parseFloat($("dimBelow").value || "0") / 100;
  const ts = typeof now === "number" ? now : performance.now();
  const orgs = [...(DATA.organisms || [])].sort((a, b) => a.energy - b.energy);
  for (const o of orgs) {
    const p = animPos(o, ts);
    const x = ox + (p.x + .5) * cell, y = oy + (p.y + .5) * cell;
    let alpha = 0.92;
    if (highlightStage >= 0 && o.stage !== highlightStage) alpha = 0.14;
    if ((o.intelligence || 0) < dimBelow) alpha *= 0.35;
    const rad = 2.4 + Math.min(6.5, o.energy / 42) + o.stage * 0.6;
    wctx.globalAlpha = alpha;
    wctx.fillStyle = orgColor(o);
    wctx.beginPath(); wctx.arc(x, y, rad, 0, 7); wctx.fill();
    if (o.stage >= 5) {
      wctx.globalAlpha = alpha * (0.22 + 0.1 * Math.sin(ts / 260 + o.id));
      wctx.beginPath(); wctx.arc(x, y, rad + 5.5, 0, 7); wctx.fill();
    }
    wctx.globalAlpha = 1;
    if (o.id === selectedId) {
      wctx.strokeStyle = "#ffffff"; wctx.lineWidth = 2;
      wctx.beginPath(); wctx.arc(x, y, rad + 4.5, 0, 7); wctx.stroke();
    }
  }
  if (ANIM && ts - ANIM.t0 >= ANIM.dur) ANIM = null;
}

function drawLoop(ts) {
  drawWorld(ts);
  if (ANIM) requestAnimationFrame(drawLoop);
}

function drawChart() {
  if (!DATA || !DATA.history || !DATA.history.length) return;
  const W = chartCanvas.width, H = chartCanvas.height, pad = 34;
  cctx.fillStyle = "#05070b"; cctx.fillRect(0, 0, W, H);
  const hist = DATA.history;
  const popMax = Math.max(50, ...hist.map(h => h.pop || 0));
  cctx.strokeStyle = "rgba(120,150,190,.25)"; cctx.lineWidth = 1;
  cctx.strokeRect(pad, 12, W - pad - 8, H - 44);
  cctx.fillStyle = "#9aa7b4"; cctx.font = "11px system-ui";
  cctx.fillText("gen " + (hist[0].gen || 0), pad, H - 14);
  cctx.fillText("gen " + (hist[hist.length - 1].gen || 0), W - pad - 44, H - 14);
  const series = [
    {key: "avg_intelligence", color: "#3fb950", max: 1},
    {key: "max_intelligence", color: "#8affc1", max: 1},
    {key: "avg_efficiency", color: "#e3b341", max: 1},
    {key: "pop", color: "#4aa8ff", max: popMax},
  ];
  for (const s of series) {
    cctx.strokeStyle = s.color; cctx.lineWidth = 2; cctx.beginPath();
    hist.forEach((h, i) => {
      const x = pad + (W - pad - 8) * (hist.length === 1 ? 1 : i / (hist.length - 1));
      const v = Math.min(1, (h[s.key] || 0) / s.max);
      const y = 12 + (H - 56) * (1 - v);
      i ? cctx.lineTo(x, y) : cctx.moveTo(x, y);
    });
    cctx.stroke();
  }
}

/* ------------------------------------------------------------------- panels */
function renderStages() {
  const counts = DATA.stage_counts || [0, 0, 0, 0, 0, 0, 0];
  const total = Math.max(1, counts.reduce((a, b) => a + b, 0));
  $("stages").innerHTML = counts.map((n, i) => `
    <div class="stage-row"><span>${STAGE_NAMES[i]}</span>
      <span class="stage-bar"><span class="stage-fill" style="display:block;width:${(100 * n / total).toFixed(1)}%;background:${STAGE_COLORS[i]}"></span></span>
      <span class="stage-n">${n}</span></div>`).join("");
}

function renderInspector() {
  const el = $("inspector");
  const o = (DATA.organisms || []).find(x => x.id === selectedId);
  if (!o) { el.innerHTML = `<p class="hint">Nothing selected. Click an organism in the scene.</p>`; $("inspTitle").textContent = "click an organism in the scene"; return; }
  $("inspTitle").textContent = `organism #${o.id}`;
  const bars = GENE_ORDER.map(g => {
    const v = o.genome[g] || 0;
    return `<div class="gene-row"><span>${g}</span>
      <span class="gene-bar"><span class="gene-fill ${SURVIVAL_GENES.has(g) ? "surv" : ""}" style="display:block;height:100%;width:${(v * 100).toFixed(0)}%;background:${SURVIVAL_GENES.has(g) ? "" : "#4aa8ff"}"></span></span>
      <span>${v.toFixed(2)}</span></div>`;
  }).join("");
  const st = o.stats || {};
  el.innerHTML = `
    <div class="hint" style="font-size:13.5px;color:var(--ink)">In plain words: this one ${STAGE_PLAIN[o.stage] || ""}.</div>
    <div class="meta"><b>${o.stage_name}</b> · intelligence <b>${(o.intelligence || 0).toFixed(3)}</b> ·
      energy <b>${o.energy}</b> · age <b>${o.age}</b> · born gen <b>${o.born_gen}</b> · lineage <b>#${o.lineage}</b></div>
    ${bars}
    <div class="kv"><span>food eaten <b>${st.food || 0}</b></span><span>tasks won <b>${st.tasks_won || 0}</b></span>
      <span>code passed <b>${st.code_ok || 0}</b></span><span>social transfers <b>${st.social || 0}</b></span>
      <span>energy spent <b>${Math.round(st.spent || 0)}</b></span></div>`;
}

function renderChampions() {
  const champs = DATA.champions || [];
  if (!champs.length) return;
  $("champions").innerHTML = champs.map(c => `
    <div class="champ"><h3>${c.task} — evolved code ✓</h3>
      <div class="meta">gen ${c.gen} · organism #${c.org_id} · intelligence ${c.intelligence} ·
      found in ${c.evaluations} program evaluations (that compute cost the organism energy!)</div>
      <pre>${String(c.code || "").replace(/</g, "&lt;")}</pre></div>`).join("");
}

function renderPhoneBrain() {
  const el = $("phoneBrain");
  const b = DATA.brain_champion;
  const e = DATA.brain_graph_champion;
  const parts = [];
  if (e) {
    parts.push(`<div class="kv" style="font-size:14px">
      <span>🧬 evolved graph brain (no training): next-token accuracy <b>${(100 * (e.accuracy || 0)).toFixed(1)}%</b></span>
      <span>nodes <b>${e.nodes}</b></span><span>edges <b>${e.edges}</b></span>
      <span>memory taps <b>${(e.taps || []).join(", ")}</b></span>
      <span>parameters <b>${e.params}</b></span>
      <span>from organism <b>#${e.org_id}</b> at gen <b>${e.gen}</b></span></div>
      <p class="hint">Its wiring — nodes, connections, memory taps, recurrent edges — evolved by mutation and selection only.
      Exportable copy: <code>brains/evo_phone_brain.py</code> + <code>evo_brain.json</code> in the repo.</p>`);
  }
  if (b) {
    parts.push(`<div class="kv" style="font-size:14px">
      <span>legacy gradient-trained brain: accuracy <b>${(100 * (b.accuracy || 0)).toFixed(1)}%</b></span>
      <span>vocabulary <b>${b.vocab_size}</b></span><span>parameters <b>${b.params}</b></span>
      <span>from organism <b>#${b.org_id}</b> at gen <b>${b.gen}</b></span></div>`);
  }
  if (parts.length) el.innerHTML = parts.join("");
}

function renderHistory() {
  const tb = document.querySelector("#historyTable tbody");
  tb.innerHTML = (DATA.history || []).slice(-9).reverse().map(h => `<tr>
    <td>${h.gen}</td><td>${h.climate}</td><td>${h.pop}</td><td>${h.avg_intelligence}</td><td>${h.max_stage}</td>
    <td>${h.births ?? "–"}</td><td>${h.starved ?? "–"}</td><td>${h.code_tried ?? 0} / ${h.code_ok ?? 0}</td></tr>`).join("");
}

function render() {
  if (!DATA) return;
  const s = DATA.summary || {};
  $("chipGen").textContent = DATA.generation;
  $("chipPop").textContent = s.pop ?? "–";
  $("chipIntel").textContent = s.avg_intelligence ?? "–";
  $("chipMaxIntel").textContent = s.max_intelligence ?? "–";
  $("chipEff").textContent = s.avg_efficiency ?? "–";
  $("chipStage").textContent = (s.max_stage ?? "–") + " · " + STAGE_NAMES[s.max_stage ?? 0].split("·")[1].trim();
  $("pollGen").textContent = "generation " + DATA.generation + (LIVE ? " · live server" : " · Pages snapshot");
  $("modeNote").textContent = LIVE
    ? "Live-server mode: Run/Step/Reset drive the real engine in server.py. This same page on GitHub Pages is read-only and polls each Actions-committed snapshot."
    : "Cloudflare/GitHub Pages mode: read-only polling of the snapshot committed by the latest 20-VM Actions block. Positions jump when a block reports back — between blocks the world is frozen here by design (the VMs evolve in silence). To step the world live, run server.py locally (see repo README).";
  for (const id of ["btnPlay", "btnStep", "btnStep5", "btnReset"]) $(id).disabled = !LIVE;
  drawWorld(performance.now()); drawChart(); renderStages(); renderInspector(); renderChampions(); renderPhoneBrain(); renderHistory();
}

/* ----------------------------------------------------------------- controls */
async function step(n) {
  if (!LIVE) return;
  const r = await fetch("/api/step", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({generations: n})});
  if (r.ok) { const d = (await r.json()).data; if (DATA) startAnim(DATA.organisms, d.organisms); DATA = d; lastGen = d.generation; lastFetchAt = Date.now(); render(); }
}
function stopPlay() {
  playing = false; clearInterval(playTimer);
  $("btnPlay").textContent = "▶ Run evolution"; $("btnPlay").classList.remove("playing");
}
function startPlay() {
  if (!LIVE) return;
  playing = true;
  $("btnPlay").textContent = "⏸ Pause"; $("btnPlay").classList.add("playing");
  playTimer = setInterval(() => step(1), SPEEDS[parseInt($("speed").value, 10)]);
}
$("btnPlay").addEventListener("click", () => playing ? stopPlay() : startPlay());
$("speed").addEventListener("change", () => { if (playing) { stopPlay(); startPlay(); } });
$("btnStep").addEventListener("click", () => step(1));
$("btnStep5").addEventListener("click", () => step(5));
$("btnClearSel").addEventListener("click", () => { selectedId = null; renderInspector(); drawWorld(performance.now()); });
$("btnReset").addEventListener("click", async () => {
  if (!LIVE || !confirm("Reset the world to pure single cells (generation 0)?")) return;
  stopPlay();
  const r = await fetch("/api/reset", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({seed: 42})});
  if (r.ok) { DATA = (await r.json()).data; lastGen = DATA.generation; selectedId = null; render(); }
});
$("dimBelow").addEventListener("input", () => {
  $("dimVal").textContent = (parseFloat($("dimBelow").value) / 100).toFixed(2);
  drawWorld(performance.now());
});

worldCanvas.addEventListener("click", ev => {
  if (!DATA) return;
  const rect = worldCanvas.getBoundingClientRect();
  const grid = (DATA.config && DATA.config.grid_size) || 48;
  const cellPx = Math.min(rect.width, rect.height) / grid;
  const ox = (rect.width - cellPx * grid) / 2 / cellPx, oy = (rect.height - cellPx * grid) / 2 / cellPx;
  const mx = (ev.clientX - rect.left) / cellPx - ox, my = (ev.clientY - rect.top) / cellPx - oy;
  let best = null, bd = 1e9;
  for (const o of DATA.organisms || []) {
    const d = (o.x + .5 - mx) ** 2 + (o.y + .5 - my) ** 2;
    if (d < bd) { bd = d; best = o; }
  }
  if (best && bd < 5) { selectedId = best.id; renderInspector(); drawWorld(performance.now()); }
});

document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "INPUT" && ev.key !== "Escape") return;
  if (ev.code === "Space") { ev.preventDefault(); playing ? stopPlay() : startPlay(); }
  else if (ev.key === "n" || ev.key === "N") step(1);
  else if (ev.key >= "1" && ev.key <= "7") setHighlight(parseInt(ev.key, 10) - 1);
  else if (ev.key === "0") setHighlight(-1);
  else if (ev.key === "r" || ev.key === "R") $("btnReset").click();
});

/* -------------------------------------------------- poll loop + status tick */
setInterval(() => {
  if (!lastFetchAt || !DATA) return;
  const unchanged = Math.max(0, Math.round((Date.now() - lastGenChangeAt) / 1000));
  const dur = unchanged < 90 ? unchanged + "s" : Math.round(unchanged / 60) + " min";
  $("pollStatus").textContent =
    `polling every ${POLL_MS / 1000}s · generation ${DATA.generation} unchanged for ${dur} · ` +
    (LIVE ? "live server stepping" : "waiting for the next 20-VM block to report back") +
    ` · ${DATA.organisms.length} organisms`;
}, 1000);
setInterval(() => { if (!playing) drawWorld(performance.now()); }, 1200);

(async () => {
  await pollOnce();
  setInterval(pollOnce, POLL_MS);
})();
