"use strict";
/* Minimal observer: creature icons = what each one is doing, plus the three
   numbers that matter (evolution stage, alive now, pruned last season). */
const $ = id => document.getElementById(id);
const STAGE_NAMES = ["Reflex cell", "Associative learner", "Remembering forager",
  "Planner", "Symbolic thinker", "Linguistic / code-capable", "Agentic coder"];
const ACT_ICON = {
  foraging: ["🍎", "finding food"],
  pattern: ["🧩", "pattern job"],
  arithmetic: ["➗", "arithmetic job"],
  maze: ["🧭", "maze job"],
  coding: ["💻", "writing code"],
  sharing: ["🤝", "sharing memories"],
  resting: ["💤", "resting"],
  fleeing: ["🏃", "fleeing a predator"],
  predator: ["🐺", "predator"],
};
const FRAME_ACTS = ["foraging", "pattern", "arithmetic", "maze", "coding", "fleeing", "sharing", "resting", "predator"];
let DATA = null, LIVE = false, selected = null;
let V2 = null;
let FRAMES = null, playhead = 0, lastFi = -1, lastFrameGen = null;

const esc = s => String(s || "").replace(/</g, "&lt;");
const gridOf = () => (DATA && DATA.config && DATA.config.grid_size) || 48;

async function load() {
  try {
    const r = await fetch("/api/state");
    if (!r.ok) throw new Error("no live server");
    const d = await r.json();
    if (!d || !d.summary || !Array.isArray(d.organisms)) throw new Error("not live data");
    LIVE = true; DATA = d;
  } catch (e) {
    if (LIVE) return; // transient error: keep last live data
    const r = await fetch("dashboard_data.json");
    DATA = await r.json();
    loadFrames();
  }
  render();
  loadV2().catch(() => {});
}

function drawStatic(t) {
  const cv = $("world");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, grid = gridOf();
  ctx.fillStyle = "#0b0f16"; ctx.fillRect(0, 0, W, H);
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  if (DATA) {
    const orgs = [...DATA.organisms].sort(
      (a, b) => (a.activity === "coding" ? 1 : 0) - (b.activity === "coding" ? 1 : 0));
    for (const o of orgs) {
      const x = ((o.x + 0.5) / grid) * W, y = ((o.y + 0.5) / grid) * H;
      const icon = (ACT_ICON[o.activity] || ACT_ICON.resting)[0];
      if (o.stage >= 6) { // gold ring = top stage
        ctx.beginPath(); ctx.arc(x, y, 17, 0, 7);
        ctx.strokeStyle = "#f5c542"; ctx.lineWidth = 2.5; ctx.stroke();
      }
      if (selected && selected.id === o.id) {
        ctx.beginPath(); ctx.arc(x, y, 20, 0, 7);
        ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.stroke();
      }
      const coding = o.activity === "coding";
      ctx.font = (coding ? 25 + 4 * Math.sin(t / 280 + o.id) : 21) + "px serif";
      ctx.fillText(icon, x, y);
    }
    for (const p of (DATA.predators || [])) {
      const x = ((p.x + 0.5) / grid) * W, y = ((p.y + 0.5) / grid) * H;
      ctx.beginPath(); ctx.arc(x, y, 19, 0, 7);
      ctx.strokeStyle = "#e5534b"; ctx.lineWidth = 2.5; ctx.stroke();
      ctx.font = "27px serif";
      ctx.fillText("🐺", x, y);
    }
  }
}

function drawReplay(t, dt) {
  const cv = $("world"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, grid = FRAMES.grid || gridOf(), F = FRAMES.frames;
  playhead += dt / 900;
  const fi = Math.floor(playhead) % F.length, fj = (fi + 1) % F.length, frac = playhead - Math.floor(playhead);
  if (fi !== lastFi) { lastFi = fi; if (F.length > 1) updateReplayStats(fi); }
  const cur = new Map(F[fi].map(r => [r[0], r])), nxt = new Map(F[fj].map(r => [r[0], r]));
  ctx.fillStyle = "#0b0f16"; ctx.fillRect(0, 0, W, H);
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  const ids = [...new Set([...cur.keys(), ...nxt.keys()])].sort((a, b) => {
    const ca = (cur.get(a) || nxt.get(a))[3] === 4 ? 1 : 0;
    const cb = (cur.get(b) || nxt.get(b))[3] === 4 ? 1 : 0;
    return ca - cb;
  });
  for (const id of ids) {
    const r = cur.get(id), s = nxt.get(id);
    const x0 = r ? r[1] : s[1], y0 = r ? r[2] : s[2];
    const x1 = s ? s[1] : x0, y1 = s ? s[2] : y0;
    const x = ((x0 + (x1 - x0) * frac + 0.5) / grid) * W;
    const y = ((y0 + (y1 - y0) * frac + 0.5) / grid) * H;
    const act = r ? r[3] : s[3], stage = r ? r[4] : s[4];
    if (act === 8) { ctx.beginPath(); ctx.arc(x, y, 19, 0, 7); ctx.strokeStyle = "#e5534b"; ctx.lineWidth = 2.5; ctx.stroke(); }
    else if (stage >= 6) { ctx.beginPath(); ctx.arc(x, y, 17, 0, 7); ctx.strokeStyle = "#f5c542"; ctx.lineWidth = 2.5; ctx.stroke(); }
    if (selected && selected.id === id) { ctx.beginPath(); ctx.arc(x, y, 20, 0, 7); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.stroke(); }
    ctx.font = (act === 4 ? 25 + 4 * Math.sin(t / 280 + id) : 21) + "px serif";
    ctx.fillText((ACT_ICON[FRAME_ACTS[act]] || ACT_ICON.resting)[0], x, y);
  }
}

let lastT = 0;
function draw(t) {
  const dt = Math.min(100, lastT ? t - lastT : 16);
  lastT = t;
  if (!LIVE && FRAMES && FRAMES.frames && FRAMES.frames.length > 1) drawReplay(t, dt);
  else drawStatic(t);
  requestAnimationFrame(draw);
}

async function loadFrames() {
  if (LIVE) return;
  try {
    const r = await fetch("frames.json");
    if (!r.ok) return;
    const d = await r.json();
    if (!d || !Array.isArray(d.frames) || !d.frames.length) return;
    if (d.start_generation !== lastFrameGen) { lastFrameGen = d.start_generation; playhead = 0; lastFi = -1; }
    FRAMES = d;
  } catch (e) { /* static mode without frames is fine */ }
}

function updateReplayStats(fi) {
  const F = FRAMES.frames, frame = F[fi].filter(r => r[0] > 0);
  const sc = {}; let maxStage = 0;
  for (const r of frame) { sc[r[4]] = (sc[r[4]] || 0) + 1; if (r[4] > maxStage) maxStage = r[4]; }
  let most = 0; for (const k in sc) if ((sc[k] || 0) > (sc[most] || 0)) most = +k;
  $("chipGen").textContent = FRAMES.start_generation + fi + 1;
  $("statStage").textContent = "Stage " + maxStage;
  $("statStageSub").textContent = `${STAGE_NAMES[maxStage] || ""} · most creatures: Stage ${most} (${sc[most] || 0})`;
  $("statPop").textContent = frame.length;
  const _ints = frame.filter(r => r[5] != null).map(r => r[5]);
  if (_ints.length) $("statIntel").textContent = (_ints.reduce((a, b) => a + b, 0) / _ints.length / 100).toFixed(4);
  if (fi > 0) {
    const prev = new Set(F[fi - 1].filter(r => r[0] > 0).map(r => r[0])), ids = new Set(frame.map(r => r[0]));
    let born = 0, pruned = 0;
    for (const id of ids) if (!prev.has(id)) born++;
    for (const id of prev) if (!ids.has(id)) pruned++;
    $("statPruned").textContent = pruned;
    $("statBornSub").textContent = `Born last season: ${born}`;
  }
}


async function loadV2() {
  try {
    const r = await fetch("v2_data.json");
    if (!r.ok) return;
    const d = await r.json();
    if (!d || d.format !== "v2-dashboard/1") return;
    V2 = d;
    renderV2();
  } catch (e) { /* v2 snapshot not published yet — panel stays in loading state */ }
}

function drawV2Chart() {
  const cv = $("v2Chart");
  if (!cv) return;
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  ctx.fillStyle = "#0b0f16"; ctx.fillRect(0, 0, W, H);
  const hist = (V2 && V2.history) || [];
  ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  if (hist.length < 2) {
    ctx.fillStyle = "#93a4bd"; ctx.font = "16px system-ui";
    ctx.fillText("Collecting v2 history season by season…", 16, 32);
    return;
  }
  const pad = 34, iw = W - pad * 2, ih = H - 56;
  const line = (key, color) => {
    const vals = hist.map(h => h[key] || 0);
    const mx = Math.max(...vals, 1), mn = Math.min(...vals, 0);
    ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.beginPath();
    vals.forEach((v, i) => {
      const x = pad + (i / (vals.length - 1)) * iw;
      const y = pad + ih - ((v - mn) / (mx - mn || 1)) * ih;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    return mx;
  };
  const maxWins = line("wins", "#ffb454");
  const maxNeurons = line("avg_neurons", "#5ec8ff");
  ctx.font = "15px system-ui";
  ctx.fillStyle = "#ffb454";
  ctx.fillText(`wins / season (max ${Math.round(maxWins)})`, pad, 22);
  ctx.fillStyle = "#5ec8ff";
  ctx.fillText(`avg neurons per brain (max ${Math.round(maxNeurons)})`, pad + 270, 22);
  ctx.fillStyle = "#93a4bd";
  ctx.fillText(`gen ${hist[0].gen} → ${hist[hist.length - 1].gen}`, pad, H - 8);
}

function renderV2() {
  if (!V2) return;
  const sm = V2.summary || {};
  $("v2Note").textContent = "Same world, second evolution: blueprints inherit, brains learn in a lifetime, culture is shared. Frozen best runs on the phone.";
  $("v2Gen").textContent = V2.generation;
  $("v2GenSub").textContent = `wins last season: ${sm.wins_last_season != null ? sm.wins_last_season : "–"}`;
  $("v2Pop").textContent = V2.pop;
  $("v2Neurons").textContent = sm.avg_neurons != null ? sm.avg_neurons : "–";
  $("v2NeuronsSub").textContent = sm.avg_max_neurons_bp != null ? `blueprint budget avg ${sm.avg_max_neurons_bp}` : "";
  $("v2Culture").textContent = (sm.culture_words || 0) + (sm.culture_procedures || 0) + (sm.culture_machine_programs || 0);
  $("v2CultureSub").textContent = `${sm.culture_words || 0} words · ${sm.culture_procedures || 0} programs · ${sm.culture_machine_programs || 0} machine programs`;
  const pct = v => v == null ? "–" : Math.round(v * 100) + "%";
  const traits = [
    ["🎯 learn rate", pct(sm.avg_learn_rate)],
    ["🧩 pattern context", sm.avg_pattern_context != null ? sm.avg_pattern_context : "–"],
    ["➗ numeric generaliser", pct(sm.avg_generalizer)],
    ["🌱 plasticity", pct(sm.avg_plasticity)],
    ["🤝 sociality", pct(sm.avg_social)],
    ["⚙️ program steps in blueprint", sm.avg_procedure_steps != null ? sm.avg_procedure_steps : "–"],
  ];
  $("v2Traits").innerHTML = traits.map(([k, v]) => `<span class="countchip">${k} · <b>${v}</b></span>`).join("");
  const ph = V2.phone;
  if (ph) {
    const bm = ph.benchmark || {};
    const kb = ph.size_bytes != null ? (ph.size_bytes / 1024).toFixed(1) + " KB" : "?";
    $("v2Phone").innerHTML =
      `📱 <b>Frozen phone model</b> (agent #${ph.agent_id}): <b>${kb}</b> · ` +
      `held-out code tasks <b>${bm.tasks_passed}/${bm.tasks_total}</b> ` +
      `(${bm.inputs_passed}/${bm.inputs_total} unseen inputs) · ` +
      `Python+C++ taught at freeze: ${(ph.python_procedures || []).length} · ` +
      `words known: ${ph.words_known} · programs: ${esc((ph.procedures_known || []).join(", ") || "none yet")}`;
  } else {
    $("v2Phone").textContent = "📱 No frozen phone model yet — the first v2 block is still running.";
  }
  const cul = V2.culture || {};
  const proLines = Object.entries(cul.procedures || {}).map(([n, e]) =>
    `<div><b>${esc(n)}</b> = ${esc((e.ops || []).join(" → "))} <span class="dim">(support ${e.support})</span></div>`).join("");
  const lexLines = Object.entries(cul.lexicon_supports || {}).map(([m, sup]) =>
    `<div>word <b>${esc(m)}</b> <span class="dim">(support ${sup})</span></div>`).join("");
  const machLines = Object.entries(cul.machine_procedures || {}).map(([n, e]) =>
    `<div>🖥️ <b>${esc(n)}</b> — ${(e.program || []).length} machine instructions <span class="dim">(support ${e.support})</span></div>`).join("");
  $("v2CultureList").innerHTML =
    (proLines || "<div>No shared programs yet.</div>") + (lexLines || "<div>No invented words yet.</div>") + machLines;
  drawV2Chart();
}

function render() {
  if (!DATA) return;
  const s = DATA.summary || {};
  $("chipGen").textContent = DATA.generation;
  $("pollNote").textContent = LIVE ? "live server"
    : (FRAMES && FRAMES.frames.length > 1 ? "playing the last v1 block (paused) · v2 panel below updates hourly" : "v1 saved snapshot (paused) · v2 panel below updates hourly");
  $("controlsCard").hidden = !LIVE;

  const maxStage = (s.max_stage != null ? s.max_stage : 0);
  $("statStage").textContent = "Stage " + maxStage;
  const counts = DATA.stage_counts || [];
  let most = 0;
  counts.forEach((c, i) => { if (c > (counts[most] || 0)) most = i; });
  $("statStageSub").textContent = counts.length
    ? `${STAGE_NAMES[maxStage] || ""} · most creatures: Stage ${most} (${counts[most]})`
    : (STAGE_NAMES[maxStage] || "");

  $("statPop").textContent = s.pop != null ? s.pop : "–";
  $("statPopSub").textContent = DATA.config && DATA.config.carrying_capacity ? `capacity ${DATA.config.carrying_capacity}` : "";
  $("statIntel").textContent = s.avg_intelligence != null ? s.avg_intelligence : "–";
  $("statIntelSub").textContent = s.max_intelligence != null ? `smartest creature: ${s.max_intelligence}` : "";

  const hist = DATA.history || [];
  const last = hist.slice(-1)[0] || {};
  const pruned = (last.starved || 0) + (last.culled || 0) + (last.aged_out || 0);
  $("statPruned").textContent = hist.length ? pruned : "–";
  $("statBornSub").textContent = hist.length ? `Born last season: ${last.births != null ? last.births : 0}` : "";

  const ac = {};
  for (const o of DATA.organisms) {
    const k = o.activity || "resting";
    ac[k] = (ac[k] || 0) + 1;
  }
  $("activityCounts").innerHTML = Object.entries(ac)
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => {
      const [ic, label] = ACT_ICON[k] || ACT_ICON.resting;
      return `<span class="countchip">${ic} ${label} · <b>${n}</b></span>`;
    }).join("");

  const champs = DATA.champions || [];
  $("champions").innerHTML = champs.length
    ? champs.map(c => `<details class="champ"><summary><b>${esc(c.task)}</b> — creature #${c.org_id}, generation ${c.gen}</summary><pre>${esc(c.code)}</pre></details>`).join("")
    : `<p class="hint">No creature has written working code yet — coding evolves late, after planning and language.</p>`;
}

$("world").addEventListener("click", ev => {
  if (!DATA) return;
  const cv = ev.currentTarget, rect = cv.getBoundingClientRect();
  const px = (ev.clientX - rect.left) * (cv.width / rect.width);
  const py = (ev.clientY - rect.top) * (cv.height / rect.height);
  if (!LIVE && FRAMES && FRAMES.frames.length > 1) {
    const F = FRAMES.frames, fi = Math.floor(playhead) % F.length, grid = FRAMES.grid || gridOf();
    let row = null, bd = Infinity;
    for (const r of F[fi]) {
      const x = ((r[1] + 0.5) / grid) * cv.width, y = ((r[2] + 0.5) / grid) * cv.height;
      const d = (x - px) ** 2 + (y - py) ** 2;
      if (d < bd) { bd = d; row = r; }
    }
    if (row && bd < 34 * 34) {
      if (row[0] < 0) { $("creatureInfo").textContent = "🐺 Predator — hunting your creatures. Sharp-eyed prey flee early, clustered prey mob it, robust prey shrug off bites."; return; }
      selected = {id: row[0]};
      const act = ACT_ICON[FRAME_ACTS[row[3]]] || ACT_ICON.resting;
      const full = (DATA.organisms || []).find(o => o.id === row[0]);
      $("creatureInfo").textContent = `#${row[0]} · Stage ${row[4]} ${STAGE_NAMES[row[4]] || ""} · ${act[0]} ${act[1]}` +
        (full ? ` · energy ${Math.round(full.energy)} · intelligence ${full.intelligence} · 🧠 ${row[6] != null ? row[6] : (full.neurons || 0)} neurons` : (row[6] != null ? ` · 🧠 ${row[6]} neurons` : "") + (row[7] ? ` · 🧬 ${row[7]} evolved neurons` : ""));
    }
    return;
  }
  const grid = gridOf();
  let best = null, bd = Infinity;
  for (const o of DATA.organisms) {
    const x = ((o.x + 0.5) / grid) * cv.width, y = ((o.y + 0.5) / grid) * cv.height;
    const d = (x - px) ** 2 + (y - py) ** 2;
    if (d < bd) { bd = d; best = o; }
  }
  if (best && bd < 34 * 34) {
    selected = best;
    const act = ACT_ICON[best.activity || "resting"] || ACT_ICON.resting;
    $("creatureInfo").textContent =
      `#${best.id} · Stage ${best.stage} ${STAGE_NAMES[best.stage] || ""} · ${act[0]} ${act[1]} · energy ${Math.round(best.energy)} · intelligence ${best.intelligence} · 🧠 ${best.neurons || 0} neurons${best.neural_nodes ? ` · 🧬 ${best.neural_nodes} evolved neurons` : ""}`;
  }
});

async function step(n) {
  if (!LIVE) return;
  const r = await fetch("/api/step", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({generations: n}),
  });
  DATA = (await r.json()).data;
  render();
}
$("btnStep").addEventListener("click", () => step(1));
$("btnStep10").addEventListener("click", () => step(10));
$("btnReset").addEventListener("click", async () => {
  if (!LIVE || !confirm("Restart life from zero?")) return;
  const r = await fetch("/api/reset", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: "{}",
  });
  DATA = (await r.json()).data;
  selected = null;
  render();
});

$("legend").innerHTML =
  Object.values(ACT_ICON).map(([ic, label]) => `<span>${ic} ${label}</span>`).join("") +
  `<span>◯ gold ring = Stage 6</span>`;

load().catch(() => {}).then(() => setInterval(() => load().catch(() => {}), 10000));
requestAnimationFrame(draw);
