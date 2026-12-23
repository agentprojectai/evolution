# 🧬 Evolution — an AI sandbox that grows intelligence from pure single cells

**No organism starts intelligent.** The first generation is 220 single cells with no planning,
no abstraction, no language and no ability to write code. Everything else — perception, memory,
learning, planning, symbolic thought, and finally *writing correct programs* — has to evolve
under one ruthless law:

> **Energy is food and money. Earning it keeps you alive; spending it on thinking, sensing,
> moving and interacting is the cost of cognition. Energy ≤ 0 is death. Run out, and you never compute again.**

The world is deliberately tilted so that intelligence pays on every rung of the ladder, while
*compute-hungry inefficiency is punished on every rung too*: a brainy organism with a wasteful
metabolism goes bankrupt faster than a dull efficient one. The survivors you end up watching are,
by construction, the ones that got smart **and** learned to do it cheaply.

---

## 👀 Watch it live (the observer sandbox)

```bash
python3 server.py            # binds 0.0.0.0:8000 (or $PORT)
# then open the printed preview URL
```

The dashboard is the “person looking from outside” view onto one real simulation:

- **The world canvas** — every organism, food, rich patches and toxins; colour by cognition
  stage (dim grey cells → glowing code-capable organisms), lineage, or intelligence. Click any
  organism to inspect its full genome and lifetime stats.
- **Controls** — *Run evolution* steps the real engine live in the server; step +1/+5 seasons;
  reset to pure single cells with a new seed. Every step is persisted to `world/` exactly like
  an Actions run.
- **Stage distribution, time-series chart** (intelligence, efficiency, population), recent-season
  table with climates/births/starvation, and **the code gallery** — actual programs evolved by
  organisms, saved when they pass hidden tests.

No server? `docs/` contains a static snapshot dashboard showing the last committed world state.

**Cloudflare (auto-detected, either project type):** the root `wrangler.toml` is dual-mode —
`pages_build_output_dir = "./docs"` for Pages projects, plus `main = "worker.js"` with
`[assets] directory = "./docs"` for Workers Builds (whose default deploy command is plain
`wrangler deploy`; worker.js just serves the assets). `docs/_headers` makes `dashboard_data.json`
uncacheable so polls are always fresh. Connect the repo in Cloudflare (**Workers & Pages → Create →
Connect to Git**), set the production branch to `arena/999bf2de-evolution` (or merge PR #1 and use
`main`), and accept the defaults — no framework preset, no build command, no dependencies.
⚠️ A Pages-only config fails under `wrangler deploy` with “Could not detect a directory containing
static files” — that's exactly why both keys are present. Deploys then follow every aggregator
commit automatically. The page polls every 10 s — paused while the tab is hidden, and it remembers
which data URL worked so it never probes.

**GitHub Pages alternative** (fallback; the sandbox API token lacks the `pages` permission so this
one is manual): **Settings → Pages → Deploy from a branch → `arena/999bf2de-evolution` `/docs`** →
`https://agentprojectai.github.io/evolution/` (after merging to `main`, switch source to `main`).

## ☁️ Running entirely in GitHub Actions — all 20 VMs at once

`.github/workflows/evolution.yml` implements exactly that:

1. **20 parallel shard jobs** (`ubuntu-latest`, `max-parallel: 20`) — the matrix technique: the
   population is partitioned by organism id into 20 island slices. **Communication is exactly two
   touches per VM per block**: checkout the committed state, then silence while the VM evolves its
   island for a whole block (default 40 seasons; overridable, or `--time-budget-seconds`), then ONE
   artifact upload. No shared database, no polling, no per-generation sync — VMs never talk to each
   other, and nobody brute-forces them into a single CPU. (_Reduce_, below, is the only meeting point.)
2. **One aggregator job — a pure reduction, it simulates nothing** — downloads all 20 shards, pools every survivor, applies *global*
   selection (seasonal energy gain + intelligence premium × efficiency, with a diversity reserve),
   breeds a migration generation that mixes the islands, collapses the 20 parallel timelines into
   one global history, deduplicates champion code, writes fresh snapshots to `world/` + `docs/`,
   and commits/pushes them back to the branch (`[skip ci]`, using `GITHUB_TOKEN`, which never
   retriggers workflows).

Run it from the **Actions tab → “Evolution World — 20 parallel shards, one world” → Run workflow**
(set seasons-per-shard and an optional seed), push to an `arena/**` branch (push-triggered runs work
from non-default branches; the aggregator's own state commits are ignored + `[skip ci]` so they never
loop), or let the 6-hour cron do it (cron only fires from the default branch — i.e. after this lands
on `main`).

Honest limits of the platform: GitHub-hosted *Linux* runners are a limited pool — “20 VMs” here is
20 parallel matrix jobs (the practical maximum worth asking for; the cap is far higher, but minutes
are minutes). Each run is therefore budgeted: shard jobs are pure-Python and finish seasons in
seconds, and state is checkpointed to the repo between runs. Nothing about the design requires a
24/7 server.

## 🌱 How evolution actually works here

### Genome (all zeros at genesis except standing variation)
| gene | what it buys |
|---|---|
| `metabolism` | efficiency — divides *every* energy bill; cheap brains win |
| `perception` | sensing radius + telling food from toxin |
| `learning` | adopting the best-fitting model; refreshing memory |
| `memory` | remembered food patches (stale memories fade) |
| `planning` | lookahead movement, maze search depth |
| `abstraction` | pattern rules: alternating/second-order sequences, precedence, code primitives |
| `language` | sharing useful memories (not random gossip) with neighbours |
| `code` | unlocked programming primitives + inner search budget for program synthesis |
| `tool_use` | cheaper/bigger planning & code search |
| `sociality`, `curiosity`, `robustness`, `fertility` | interaction, exploration, toxin/harsh-season tolerance, reproduction drive |

Intelligence = weighted composite of the cognitive genes. **Stages:** 0 reflex cell →
1 associative learner → 2 remembering forager → 3 planner → 4 symbolic thinker →
5 linguistic/code-capable → 6 agentic coder.

### One season
1. **Climate** picks the pressure: *plenty*, *hidden gardens* (sparse, clustered food — memory pays),
   *toxin bloom* (perception pays), *drought* (efficiency pays), *winter*, *task festival* (thinking pays premium).
2. **Foraging** on a 48×48 grid: movement is a real function of perception/memory/learning/planning;
   sensing, moving and a bigger brain all cost energy per tick.
3. **Paid cognitive work** — the stack that makes intelligence profitable, unlocked Red-Queen style
   as population intelligence rises, so there is always a next rung:
   sequence prediction → arithmetic with precedence → maze planning → **code writing**
   (see below). Every internal solver step is billed — thinking tokens are energy.
4. **Death & breeding**: energy ≤ 0 dies mid-season and never computes again; ~28 % of carrying
   capacity turns over every season among parents with genuine surplus (fitness = this season's
   energy *gain* + intelligence premium × efficiency — hoarded wealth alone can't win), with
   crossover + mutation. Lifespan is enforced; bodies can't hoard past the energy cap.

Expected arc (observed locally, seed 42): efficiency climbs first (cheap metabolism is pure profit),
intelligence then accelerates once brains are affordable — avg intelligence ≈0.02 at genesis,
≈0.15 by ~gen 90, ≈0.57 by gen 120 with the first hidden-test-passing programs evolving soon after.
Your mileage varies by seed; that's rather the point.

### Writing code, evolved
High-stage organisms enter the code market. Their `code`/`abstraction`/`language`/`tool_use` genes
determine which programming primitives exist for them at all (level 0: `sum`, `len`, constants →
level 4: list comprehensions over filtered/mapped lists, conditionals…) and how large an inner
population of candidate programs they can afford to grow. A small genetic-programming loop runs
*inside that organism's lifetime*, testing candidates on visible examples; the engine grades the
winner on **hidden tests** and pays ~95 energy (scaled by efficiency) only on a real pass, billed
per candidate evaluated. Early champions are things like `return sum([x*x for x in xs])` for
sum-of-squares — genuinely evolved, genuinely correct, and saved under `champions/` + the dashboard.
A wasteful search burns the reward before it earns it: efficiency is selected even here.

### Tiny phone brains: evolved builders, learned symbols
Stage-≥2 organisms can train a real (tiny) neural next-token model on
English/Python/C++ token streams (`corpus/` seed texts + procedurally varied
templates). The genome does not store weights — it encodes the *brain-builder*:
context length (memory), hidden width (planning/tool), learning rate, and how
many symbols the vocabulary may contain (language + code + abstraction).
Lifetime training is billed as energy and paid by accuracy gain, so evolution
selects builders that learn well per joule. The best builder is kept as
`brain_champion`; `python3 scripts/export_brain.py --steps 6000 --update-state`
retrains it deterministically and writes `brains/phone_brain.py` +
`phone_brain.json` — a dependency-free runner you can copy to a phone Python
app. Honest scale: ≈200–420 symbol vocabulary, ≈12k–26k parameters,
next-token accuracy in the teens of percent on held-out seed text — a working
toy language model, not a phone ChatGPT. It grows with (a) bigger/better
corpora dropped into `corpus/`, (b) memory/planning genes widening context and
hidden layers, and (c) language-tagged streams + quantization on the roadmap.

### Architecture leaps: evolving the wiring itself
`TinyBrain` is one fixed design. `evolution/arch_brain.py` + `arch_search.py`
evolve the *wiring*: context mixer (`window` concat · `pool` attention-pool ·
`decay` recurrent-decay summary · `gated` GLU-style window · `conv` weight-shared
convolution), head depth with residual connection, context length, widths,
decay and learning rate. A population of wirings is trained on the same
streams and selected by held-out accuracy per parameter, against a fixed
window-MLP baseline that always competes. `python3 scripts/run_arch_search.py`
writes the winning blueprint to `architectures/best_architecture.json` and
retrains it into `brains/arch_brain.json` + `brains/arch_phone_brain.py`.
Honest framing: the block families are human-designed (like nature's chemistry);
evolution discovers the combination, sizing and hyperparameters — the leap is
searched, not drawn. Whether a discovered wiring beats the baseline at toy
scale is reported in the JSON's history, every run.

### Pure-evolution graph brains, living in the shared world (current main direction)
The sections above describe earlier gradient-trained experiments (kept as
exported artifacts/baselines). The main brain path now follows the organisms
themselves: a brain is a **graph** (input taps for past symbols, hidden nodes
with activations, weighted edges, recurrent previous-timestep edges, output
nodes). Newborns start with a near-empty proto-graph (0–3 nodes, sparse
random edges ≈ a random bigram scorer). **Nothing is gradient-trained** —
wiring and weights change only by mutation at reproduction (add/remove node
or edge, add input tap, duplicate node, change activation) and by *social
grafting*: neighbours in the shared world can copy a fragment of each other's
wiring for an energy fee, gated by sociality/language genes — the same
horizontal-sharing behaviour as memory sharing, one level up. Brains are
evaluated by forward passes on symbol-stream chunks in the symbol market
(accuracy pays energy; executed edges cost energy), so bigger brains must
earn their compute. `scripts/run_evo_brain.py` runs this as a standalone
experiment and exports the champion graph to `brains/evo_phone_brain.py`.
The shared environment is unchanged: one grid world, climates, foraging,
toxins, social memory sharing, reproduction with crossover/mutation — graph
brains inherit through exactly the same reproduction as genome genes.

## 🗂️ Map of the repo
```
evolution/
  genome.py       genes, intelligence/stages, mutation & breeding
  engine.py       the world: foraging, climates, energy economy, selection
  tasks.py        prediction / arithmetic / maze solvers (genome-gated, step-billed)
  code_solver.py  programming primitives, GP search, hidden-test grading, champion code
  tiny_brain.py   trainable tiny neural LM whose architecture is decoded from the genome
  arch_brain.py   wiring-variable LM (mixers/depth are genes) + arch_search.py (evolution of wirings)
  evo_brain.py    pure-evolution graph brains: proto-graphs, structural mutation, social grafting, forward-only fitness
  report.py       world/dashboard/docs snapshots (+ champion .py exports)
dashboard/        observer UI (canvas world, inspector, charts, code gallery)
server.py         live observer + stepper (stdlib only)
scripts/
  run_evo_brain.py  evolve graph brains with NO training; export champion to brains/
  run_local.py    evolve locally, persist snapshots
  run_shard.py    one Actions VM = one island of the one world
  merge_shards.py aggregator: 20 islands -> one world, committed state
tests/            unittest suite (genome, solvers, code synthesis, world bounds)
world/            committed living state: world_state.json, dashboard_data.json,
                  history.jsonl (full timeline), summary.md
champions/        evolved programs as runnable .py files
corpus/           seed English/Python/C++ streams brains learn from
brains/           exported champion tiny-brain weights + phone runner
.github/workflows/evolution.yml   the 20-VM pipeline
```

## 🧪 Local quick start
```bash
python3 scripts/run_local.py --generations 60 --reset   # genesis -> 60 seasons (~seconds)
python3 scripts/run_local.py --generations 60            # continue the same world
python3 server.py                                        # watch / step it live
python3 -m unittest discover -s tests -v
# emulate the Actions pipeline locally:
python3 scripts/run_shard.py --shard 0 --shards 20 --generations 8 --out /tmp/s0.json
python3 scripts/merge_shards.py --input /tmp
```
No dependencies beyond the Python 3.11+ standard library.

## ⚠️ Honest scope & roadmap
This is a true evolutionary system, but be clear-eyed about what “evolved code” means here:
organisms do **not** evolve LLM weights from scratch (nobody can, on Actions minutes), and they
don't call a hosted model per organism. What evolves is a genome that gates real cognitive
machinery — learning/memory/planning algorithms and a genetic-programming synthesizer over an
expanding primitive set — selected by an energy economy that pays for exactly the abilities we want.
The research questions are real ones: does an intelligence premium + efficiency pressure produce
cheap, general cognition? How fast do stages ratchet? Where does it plateau?

Natural next steps: plug a *budgeted* real LLM as a late-stage “tool” organ (still energy-billed per
token, only affordable to stage-6 agentic coders), networked multi-repo islands with migration
artifacts, and letting champion organisms' code become heritable cultural artifacts.
