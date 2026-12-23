/* Evolution dashboard: renders the committed/live world state, draws the
   world + charts on canvas, and (in live-server mode) steps the simulation. */
"use strict";
const STAGE_NAMES = ["0 · Reflex cell", "1 · Associative learner", "2 · Remembering forager",
  "3 · Planner", "4 · Symbolic thinker", "5 · Linguistic / code-capable", "6 · Agentic coder"];
const STAGE_COLORS = ["#5b6b82", "#7d8aa0", "#4aa8ff", "#39d98a", "#b6f09c", "#ffe066", "#ff9de2"];
const SURVIVAL_GENES = new Set(["metabolism", "robustness", "fertility", "curiosity"]);
const GENE_ORDER = ["perception", "learning", "memory", "planning", "abstraction", "language",
  "code", "tool_use", "metabolism", "sociality", "curiosity", "robustness", "fertility"];

let DATA = null;          // dashboard_data payload
let LIVE = false;         // true when served by server.py (/api/state)
let selectedId = null;
let playing = false, playTimer = null;
let trails = [];          // last positions per org id (fade trails)

const $ = id => document.getElementById(id);
const worldCanvas = $("world"), wctx = worldCanvas.getContext("2d");
const chartCanvas = $("chart"), cctx = chartCanvas.getContext("2d");

async function loadData() {
  const tries = ["/api/state", "dashboard_data.json", "world/dashboard_data.json", "../world/dashboard_data.json"];
  for (const url of tries) {
    try {
      const r = await fetch(url, {cache: "no-store"});
      if (r.ok) {
        DATA = await r.json();
        LIVE = url.startsWith("/api");
        return true;
      }
    } catch (e) { /* try next */ }
  }
  return false;
}

function orgColor(o) {
  const mode = $("colorMode").value;
  if (mode === "lineage") return `hsl(${o.hue || 180} 70% 62%)`;
  if (mode === "intelligence") {
    const t = Math.min(1, o.intelligence || 0);
    return `hsl(${210 - t * 165} 85% ${45 + t * 20}%)`;
  }
  return STAGE_COLORS[o.stage] || "#888";
}

function drawWorld() {
  if (!DATA) return;
  const W = worldCanvas.width, H = worldCanvas.height;
  const grid = (DATA.config && DATA.config.grid_size) || 48;
  const sx = W / grid, sy = H / grid;
  wctx.fillStyle = "#070c13"; wctx.fillRect(0, 0, W, H);
  // grid
  wctx.strokeStyle = "rgba(70,100,140,.13)"; wctx.lineWidth = 1;
  wctx.beginPath();
  for (let i = 0; i <= grid; i += 4) {
    wctx.moveTo(i * sx, 0); wctx.lineTo(i * sx, H);
    wctx.moveTo(0, i * sy); wctx.lineTo(W, i * sy);
  }
  wctx.stroke();
  // resources
  for (const r of DATA.resources || []) {
    const x = (r.x + .5) * sx, y = (r.y + .5) * sy;
    if (r.kind === "toxin") {
      wctx.strokeStyle = "#ff6b6b"; wctx.lineWidth = 1.6;
      wctx.beginPath();
      wctx.moveTo(x - 3, y - 3); wctx.lineTo(x + 3, y + 3);
      wctx.moveTo(x + 3, y - 3); wctx.lineTo(x - 3, y + 3);
      wctx.stroke();
    } else {
      wctx.fillStyle = r.kind === "rich" ? "#ffe066" : "#2ea86a";
      wctx.beginPath(); wctx.arc(x, y, r.kind === "rich" ? 2.6 : 2.0, 0, 7); wctx.fill();
    }
  }
  // organisms (smallest first so the bright evolved ones sit on top)
  const orgs = [...(DATA.organisms || [])].sort((a, b) => a.energy - b.energy);
  for (const o of orgs) {
    const x = (o.x + .5) * sx, y = (o.y + .5) * sy;
    const rad = 2.2 + Math.min(6, o.energy / 45) + o.stage * 0.55;
    wctx.fillStyle = orgColor(o);
    wctx.globalAlpha = o.id === selectedId ? 1 : 0.88;
    wctx.beginPath(); wctx.arc(x, y, rad, 0, 7); wctx.fill();
    if (o.stage >= 5) { // code-capable glow
      wctx.globalAlpha = .25 + .12 * Math.sin(Date.now() / 280 + o.id);
      wctx.beginPath(); wctx.arc(x, y, rad + 5, 0, 7); wctx.fill();
    }
    wctx.globalAlpha = 1;
    if (o.id === selectedId) {
      wctx.strokeStyle = "#fff"; wctx.lineWidth = 1.8;
      wctx.beginPath(); wctx.arc(x, y, rad + 4, 0, 7); wctx.stroke();
    }
  }
}

function drawChart() {
  if (!DATA || !DATA.history || !DATA.history.length) return;
  const W = chartCanvas.width, H = chartCanvas.height, pad = 34;
  cctx.fillStyle = "#070c13"; cctx.fillRect(0, 0, W, H);
  const hist = DATA.history;
  const popMax = Math.max(50, ...hist.map(h => h.pop || 0));
  cctx.strokeStyle = "rgba(120,150,190,.25)"; cctx.lineWidth = 1;
  cctx.strokeRect(pad, 12, W - pad - 8, H - 44);
  cctx.fillStyle = "#8fa3bb"; cctx.font = "11px system-ui";
  cctx.fillText("gen " + (hist[0].gen || 0), pad, H - 14);
  const last = hist[hist.length - 1];
  cctx.fillText("gen " + (last.gen || 0), W - pad - 44, H - 14);
  const series = [
    {key: "avg_intelligence", color: "#39d98a", max: 1},
    {key: "max_intelligence", color: "#8affc1", max: 1},
    {key: "avg_efficiency", color: "#ffb454", max: 1},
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
  cctx.fillStyle = "#dbe6f4"; cctx.font = "12px system-ui";
  cctx.fillText(`avg intelligence now ${DATA.summary.avg_intelligence ?? "–"}`, pad + 8, 24);
}

function renderStages() {
  const el = $("stages");
  const counts = DATA.stage_counts || [0, 0, 0, 0, 0, 0, 0];
  const total = Math.max(1, counts.reduce((a, b) => a + b, 0));
  el.innerHTML = counts.map((n, i) => `
    <div class="stage-row">
      <span>${STAGE_NAMES[i]}</span>
      <span class="stage-bar"><span class="stage-fill" style="display:block;width:${(100 * n / total).toFixed(1)}%;background:${STAGE_COLORS[i]}"></span></span>
      <span class="stage-n">${n}</span>
    </div>`).join("");
}

function renderInspector() {
  const el = $("inspector");
  const o = (DATA.organisms || []).find(x => x.id === selectedId);
  if (!o) { el.innerHTML = `<p class="hint">No organism selected yet. Click one in the world.</p>`; return; }
  $("inspTitle").textContent = `organism #${o.id}`;
  const bars = GENE_ORDER.map(g => {
    const v = o.genome[g] || 0;
    return `<div class="gene-row"><span>${g}</span>
      <span class="gene-bar"><span class="gene-fill ${SURVIVAL_GENES.has(g) ? "surv" : ""}" style="display:block;height:100%;width:${(v * 100).toFixed(0)}%"></span></span>
      <span>${v.toFixed(2)}</span></div>`;
  }).join("");
  const st = o.stats || {};
  el.innerHTML = `
    <div class="meta"><b>${o.stage_name}</b> · intelligence <b>${(o.intelligence || 0).toFixed(3)}</b> ·
      energy <b>${o.energy}</b> · age <b>${o.age}</b> · born gen <b>${o.born_gen}</b> · lineage <b>#${o.lineage}</b></div>
    ${bars}
    <div class="kv"><span>food eaten <b>${st.food || 0}</b></span><span>tasks won <b>${st.tasks_won || 0}</b></span>
      <span>code passed <b>${st.code_ok || 0}</b></span><span>social transfers <b>${st.social || 0}</b></span>
      <span>energy spent <b>${Math.round(st.spent || 0)}</b></span></div>`;
}

function renderChampions() {
  const el = $("champions");
  const champs = DATA.champions || [];
  if (!champs.length) return; // keep the explanatory placeholder
  el.innerHTML = champs.map(c => `
    <div class="champ">
      <h3>${c.task} — evolved code ✓</h3>
      <div class="meta">gen ${c.gen} · organism #${c.org_id} · intelligence ${c.intelligence} ·
        found in ${c.evaluations} program evaluations (compute spent energy!)</div>
      <pre>${c.code.replace(/</g, "&lt;")}</pre>
    </div>`).join("");
}

function renderHistory() {
  const tb = document.querySelector("#historyTable tbody");
  const rows = (DATA.history || []).slice(-9).reverse();
  tb.innerHTML = rows.map(h => `<tr><td>${h.gen}</td><td>${h.climate}</td><td>${h.pop}</td>
    <td>${h.avg_intelligence}</td><td>${h.max_stage}</td><td>${h.births ?? "–"}</td>
    <td>${h.starved ?? "–"}</td><td>${h.culled ?? "–"}</td><td>${h.code_tried ?? 0} / ${h.code_ok ?? 0}</td></tr>`).join("");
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
  $("chipMode").textContent = LIVE ? "live server" : "snapshot";
  $("liveNote").textContent = LIVE
    ? "Live mode: stepping runs the real simulation in the server and saves the world state."
    : "Snapshot mode (GitHub Pages / static): data committed by the last GitHub Actions run. Serve with server.py to step it live.";
  for (const id of ["btnPlay", "btnStep", "btnStep5", "btnReset"]) $(id).disabled = !LIVE;
  drawWorld(); drawChart(); renderStages(); renderInspector(); renderChampions(); renderHistory();
}

async function step(n) {
  if (!LIVE) return;
  $("btnStep").disabled = true;
  try {
    const r = await fetch("/api/step", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({generations: n})});
    if (r.ok) { DATA = (await r.json()).data; render(); }
  } finally { $("btnStep").disabled = false; }
}

async function resetWorld() {
  if (!LIVE || !confirm("Reset the world to pure single cells (generation 0)?")) return;
  stopPlay();
  const seed = parseInt($("seedInput").value || "42", 10);
  const r = await fetch("/api/reset", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({seed})});
  if (r.ok) { DATA = (await r.json()).data; selectedId = null; render(); }
}

function stopPlay() {
  playing = false; clearInterval(playTimer);
  $("btnPlay").textContent = "▶ Run evolution"; $("btnPlay").classList.remove("playing");
}
function startPlay() {
  if (!LIVE) return;
  playing = true;
  $("btnPlay").textContent = "⏸ Pause"; $("btnPlay").classList.add("playing");
  const tick = () => step(1);
  playTimer = setInterval(tick, parseInt($("speed").value, 10));
}

$("btnPlay").addEventListener("click", () => playing ? stopPlay() : startPlay());
$("speed").addEventListener("change", () => { if (playing) { stopPlay(); startPlay(); } });
$("btnStep").addEventListener("click", () => step(1));
$("btnStep5").addEventListener("click", () => step(5));
$("btnReset").addEventListener("click", resetWorld);
$("colorMode").addEventListener("change", drawWorld);

worldCanvas.addEventListener("click", ev => {
  if (!DATA) return;
  const rect = worldCanvas.getBoundingClientRect();
  const grid = (DATA.config && DATA.config.grid_size) || 48;
  const mx = (ev.clientX - rect.left) / rect.width * grid;
  const my = (ev.clientY - rect.top) / rect.height * grid;
  let best = null, bd = 1e9;
  for (const o of DATA.organisms || []) {
    const d = (o.x + .5 - mx) ** 2 + (o.y + .5 - my) ** 2;
    if (d < bd) { bd = d; best = o; }
  }
  if (best && bd < 4) { selectedId = best.id; renderInspector(); drawWorld(); }
});

// gentle pulse animation for glow even when paused
setInterval(() => { if (DATA && !playing) drawWorld(); }, 900);

(async () => {
  if (await loadData()) render();
  else document.body.insertAdjacentHTML("beforeend",
    `<p style="padding:0 22px;color:#ff6b6b">No world data found. Run <code>python3 scripts/run_local.py --generations 30</code> first, or serve via <code>python3 server.py</code>.</p>`);
})();
