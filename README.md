# Evolution Sandbox — life that starts at zero and thinks its way up

A tiny artificial-life world running in this repository. Creatures start with
**zero intelligence** — no language, no planning, no code, just reflexes. They
live together in one shared world, compete for food, help each other, do jobs,
and die. The ones whose bodies happen to work better leave more babies. Over
many generations the population evolves memory, planning, language, and
eventually writes **real, working Python code** — all by natural selection,
with no teacher and no training from outside. Nothing in here is a chatbot or
a language model; every ability below is a body trait that evolution had to
build from nothing.

## v2 — current direction (evolved blueprint, lifetime learning, phone freeze)

The goal was reconsidered in human terms: a coding agent for a small
smartphone that is **evolved like humans** — evolution builds a baby-brain
*blueprint* (architecture only, no knowledge), a *lifetime* gathers the
information (patterns, invented language, learned procedures wired in as
memory, neurons growing/pruning under an energy budget), and a population
interacting in one sandbox builds *culture* (shared words and tested
programs). The 20 GitHub VMs accelerate the evolution in silent blocks; the
resulting model is then **frozen** to one small JSON and run standalone on
the phone (`evolution_v2/phone.py`). This is **not usual AI training**: no
gradients or datasets — blueprints evolve by selection, information is
learned/pruned inside a lifetime and shared as culture. Route A: evolution
never sees Python/C++ — those are taught only in the freeze lifetime, as
learned knowledge in the frozen phone model (blueprint unchanged).
**v1 compute is paused** (no schedule/push trigger); all 20 VMs serve v2
**as ARM64 execution** (like your phone's chipset). Each agent also has a real inner computer (registers, memory, jumps) whose fault feedback — burns on bad programs — teaches by consequence, not instruction. A 5-minute restarter
watchdog resumes evolution from saved state whenever it stops. v2 appears on **this same webpage**
(a second panel fed by `docs/v2_data.json`: blueprint traits, culture,
frozen phone size + held-out benchmark), evolves hourly on the same
20-VM silent-block protocol, and includes text/dict tool jobs and
bug-repair episodes. Full design + kill-gates:
**[V2_DESIGN.md](V2_DESIGN.md)**. Run it: `python3 scripts/run_v2_local.py
--reset --generations 20 --export phone_model.json`. Everything below
describes the **v1 archive** (frozen at generation 316+, untouched by v2).

## How a creature works

- **Genes (13 dials):** perception, learning, memory, planning, abstraction,
  language, code, tool_use, metabolism, sociality, curiosity, robustness,
  fertility. A newborn founder has all the thinking ones at **0**.
- **Intelligence** is a score made from those genes. There are 7 life stages,
  from *Reflex cell* (stage 0) to *Agentic coder* (stage 6).
- **Neurons grow and prune with learning.** Each creature carries a neuron
  pool sized at birth by its memory/learning/abstraction genes. Winning paid
  brain jobs can grow the pool (gated by the learning gene, paid in energy);
  useless neurons are pruned in idle or hungry seasons, and every neuron
  costs upkeep. Bigger pools think a little better (log-scaled, capped) —
  so selection favours creatures whose brains pay for themselves. Pools are
  added additively to existing saves and only act from the next season.
  Their wiring evolves too: each creature carries a small graph of neuron
  kinds (step, leaky, oscillatory, relu, tanh, linear) wired from its senses
  to thinking modulators — inherited with mutations and grown/pruned by
  experience, so evolution discovers neuron types fitted to each lineage's
  niche. We supply only the toolkit; nobody designs the brains.
- **Energy is life.** Creatures earn it by finding food and finishing paid
  jobs. They spend it on staying alive, moving, sensing, and thinking —
  smarter brains cost more per moment, so wasteful thinkers starve.
  At zero energy, the creature dies. Babies inherit a mix of both parents'
  genes with small random changes.
- **The world** is one shared grid with changing climates (plenty, drought,
  toxin blooms, task festivals…), food patches, poisonous spots — and 🐺 predators that hunt, evolve, and multiply. Prey survive by noticing danger early, fleeing, remembering danger spots, warning neighbours, and mobbing attackers in groups. Neighbours
  who have evolved language and sociality share memories of good feeding spots
  — helping pays, because helpers and helped both survive better.
- **Jobs** pay energy, but only creatures whose genes have evolved the right
  toolkit can attempt them: pattern prediction, arithmetic, maze planning.
  As the whole population gets smarter, the jobs get harder too.
- **Coding** is the summit: a creature with enough planning + abstraction +
  language + code genes can search for a Python program. The program is tested
  on hidden inputs; it only pays if it is actually correct. Winners are saved
  as real files in `champions/` — you can run them yourself.

## Watch it evolve

- **Website (static):** connect this repo to Cloudflare Pages *or* deploy the
  Worker — `wrangler.toml` is set up for both, no build settings to hunt for.
  The page polls the committed snapshot in `docs/` and updates itself.
- **Live locally:** `python3 server.py` then open the printed page — you can
  step, play/pause, and reset the real engine.
- **Headless:** `python3 scripts/run_local.py --generations 50`
  (add `--reset` to restart life from absolute zero and watch intelligence
  climb from ~0.02).

## Guardrails against overfitting and cheating

Evolution is good at finding shortcuts, so the sandbox has explicit
guardrails. Each one is enforced in code and covered by tests:

1. **Fresh held-out tests for code (the big one).** Passing the fixed
   practice/hidden cases is only the first gate. Before a program can become
   a champion or earn the full reward, it must pass **two independently
   generated batches of brand-new test inputs** (including empty,
   single-element, all-equal and all-negative lists), 100% each. A program
   that merely memorized or lucked into the fixed cases — the exact failure
   mode of the deleted graph-brain experiment — is rejected, earns nothing, pays an overfitting energy
   penalty (next point), and is counted in the creature's
   `code_rejected` / `code_overfit` stats. No fixed test set is ever "the exam" twice.
2. **Verification is billed — and overfitting burns energy.** Fresh-test
   evaluations cost the organism energy like any other computation, so there
   is no free way to brute-force a pass. A program that aces the practice
   examples but fails unseen tests (the overfit signature) earns **no**
   partial reward and pays an extra penalty (14 × its cost factor) on top of
   the search cost. Repeat overfitting drains the creature's energy, and
   selection additionally prunes lineages with overfit attempts (a fitness
   penalty per attempt) — exactly the ones whose search produces memorizers
   instead of general programs.
3. **Puzzles change shape.** Sequence lengths (8–12 terms), maze sizes
   (7–13), and arithmetic operand ranges are redrawn on every attempt and
   widen as the population improves. There is no fixed puzzle form for a
   lineage to specialize on.
4. **A rising finish line.** Job difficulty follows the population's average
   intelligence (curriculum tiers), so yesterday's trick stops paying.
5. **No immortal specialists.** Every creature ages and dies regardless of
   wealth, and selection always keeps a diversity reserve of unlike genomes.
   One brittle lineage cannot lock the population in.
6. **Champions must keep improving.** A saved champion program is only
   replaced by a verified program found with fewer evaluations.
7. **Upgrades never erase evolution.** New mechanics (predators, activities,
   replay frames) load old saves additively — missing fields are defaulted,
   never invented by rewriting creatures — and take effect from the next
   season. Population, genomes, history, and champions carry over untouched;
   a continuity test pins this behaviour.

These reduce overfitting risk; they do not eliminate it — at toy scale a
lucky program can still occasionally slip through, which is exactly why the
fresh batches are regenerated every time instead of trusted once.

## The 20-computer protocol

GitHub Actions runs 20 machines at once. The population is split by organism
ID (a matrix-style partition): each machine takes its slice, evolves it in
silence for a whole block of seasons (12 by default; blocks land hourly), and uploads one result
file. The aggregator only *merges* finished slices into the one shared world —
it never re-runs their work. Two touches per machine per block: check out,
upload once. Each block's seasons are recorded as replay frames, so the page plays the
latest block season-by-season with smooth motion and keeps moving between
blocks; fresh frames land hourly.

## Repository map

```
evolution/
  genome.py      the 13 genes, intelligence/stage scores, breeding
  engine.py      the shared world: food, climates, jobs, death, babies
  tasks.py       paid puzzle jobs (patterns, arithmetic, mazes)
  code_solver.py searching for real Python programs, graded on hidden tests
  report.py      writes the snapshots the website reads
scripts/
  run_local.py   run the world on this machine
  run_shard.py   one island of the world (used by GitHub Actions)
  merge_shards.py merges the 20 islands back into one world
world/           the living saved world (generation, creatures, history)
champions/       real Python programs evolved code-writers produced
dashboard/       the web page (docs/ is its published copy)
server.py        optional live server for watching/stepping locally
```

## Honest limits

This is a toy-scale sandbox, not a mind-maker. Emergence is real but slow:
hundreds of generations to go from reflexes to coders, and the coding tasks
are small integer-list Python problems. What it demonstrates is the *path*:
zero intelligence → survival pressure → evolved tools for thinking → evolved
language and code — with every step paid for in energy and kept only if it
helped the creature live. (Earlier gradient-trained "brain" experiments were
removed; the creature's evolved genome is the only brain here.)
