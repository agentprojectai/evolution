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
};
let DATA = null, LIVE = false, selected = null;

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
  }
  render();
}

function draw(t) {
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
  }
  requestAnimationFrame(draw);
}

function render() {
  if (!DATA) return;
  const s = DATA.summary || {};
  $("chipGen").textContent = DATA.generation;
  $("pollNote").textContent = LIVE ? "live server" : "saved snapshot · updates after each 20-machine block";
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
  $("statPopSub").textContent = s.avg_intelligence != null ? `avg intelligence ${s.avg_intelligence}` : "";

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
      `#${best.id} · Stage ${best.stage} ${STAGE_NAMES[best.stage] || ""} · ${act[0]} ${act[1]} · energy ${Math.round(best.energy)} · intelligence ${best.intelligence}`;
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
