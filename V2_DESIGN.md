# Evolution v2 — evolved blueprint, lifetime learning, culture, phone freeze

Approved direction: do it like humans, accelerated with 20 VMs.

A coding agent for a small smartphone that is **evolved like a human mind**,
not trained like a giant server model:

- **Evolution builds the blueprint** — the baby brain's starting plan.
- **A lifetime gathers the information** — patterns, words, procedures are
  learned during life and wired in as memory.
- **Interaction makes culture** — many agents in ONE shared sandbox invent
  signals, teach each other, and store tested procedures outside any single
  brain, so knowledge compounds across generations.
- **Then the model is frozen** and run on a phone for the main use.

v1 (world/, gen 316+, predators/neuron pools/graphs) is frozen as an archive.
v2 code never writes v1 state. Nothing from v1 is deleted.

## The three layers (kept strictly separate)

| Layer | Evolves / changes | Contains | Does NOT contain |
|---|---|---|---|
| 1. Blueprint (genes) | slowly, across generations | module capacities: pattern context, symbol slots + signal composition, procedure capacity/depth, learning rate, plasticity, sociality, exploration, neuron budget, metabolism | any word meaning, any pattern, any program |
| 2. Brain memory (lifetime) | fast, inside one life | learned pattern transitions, learned lexicon (signal ↔ meaning), learned procedures (tool-op sequences) | inherited knowledge (a newborn starts empty) |
| 3. Culture (population) | fastest, across lives | shared lexicon entries and tested procedures other agents can copy | — |

This separation is the whole design. A newborn blueprint must score at
chance; the *same* blueprint after a lifetime of experience must be capable.
If knowledge ever appears in the blueprint, the design is broken.

## Language and coding as learned memory in the blueprint

The blueprint contains the *architecture for* language and pattern solving:

- **Pattern solving:** context slots (how much history the brain can use),
  an exact-transition memory, and an optional numeric generaliser
  (next − last, patterns of differences) — the *machinery* of prediction.
  Which sequences exist is learned.
- **Language:** a supply of signal primitives and composition slots
  (signal length). The blueprint says "a word is built from N slots";
  *which* signal means *food* or *danger* is invented in a lifetime,
  differs between groups, and spreads socially. Meaning is never in genes.
- **Coding language:** tool operations are environment physics (like
  builtins: sum, filter, map, double…). A *program* is a learned sequence
  of those operations stored in procedure memory and in culture. The
  blueprint limits program length/depth/capacity; the programs themselves
  are memories. Coding = practised, tested, shared procedures.

So a language, and later a coding language, *run in the blueprint* as
learned memory — exactly like a human child: born with the capacity for
language, learning a particular language in life.

## Variable neurons, one interacting population

Neuron count is not fixed (human brains never were):

- The blueprint carries a **max neuron budget**, itself evolvable.
- The actual count **grows** when learning allocates pattern contexts,
  lexicon entries, and procedure steps, and **prunes** when memories are
  evicted or idle. Every neuron costs energy upkeep.
- All agents live in **one shared sandbox**, seeing/hearing/broadcasting to
  each other. The 20 VMs are only a *compute partition* (silent blocks,
  merge after) — not evolutionary isolation. Migration + culture merge at
  every block, so the population stays one gene-and-culture pool.

## 20-VM acceleration protocol (same discipline as v1)

1. Each VM takes a deterministic island slice of the population.
2. It evolves in silence for a whole block (default 12 seasons): patterns,
   communication, procedure practice, cultural sharing, selection of
   blueprints. Zero communication during the block.
3. One artifact upload per VM. The aggregator is a pure reduction: pool
   survivors, select globally, merge culture (majority-supported signals
   win conflicts), one migration breeding step. It never re-simulates.
4. The merged world's best agent can be **frozen** at any time.

## Freeze → phone

`freeze(agent)` exports one small JSON: blueprint + learned memories only.

`evolution_v2/phone.py` is a standalone runtime (stdlib only, no sandbox,
no v1 engine): it predicts patterns, translates the learned language, and
executes learned procedures on new inputs. Reported size = JSON bytes.
The phone test is: copy only the frozen JSON + `phone.py` behaviour into a
clean process, give it unseen inputs/tasks, measure pass/time/size.
`scripts/run_v2_local.py --export phone_model.json` produces a frozen model.

## Fitness = capability per budget (not fake intelligence)

Selection uses lifetime success (patterns predicted, messages understood,
procedures verified on unseen inputs) paid for in real simulated costs:
activations × cost factor, neuron upkeep, bytes of memory. The
"intelligence premium" hand-payment of v1 is gone. If a blueprint trait
doesn't help in the sandbox, it isn't kept.

## Kill-gates (prove each layer before adding the next)

0. **Blueprint knows nothing:** newborn at chance on pattern/language/
   procedure tasks.
1. **Lifetime learning works:** after experience, same blueprint clearly
   beats chance on *held-out* items from the same family; neurons grew;
   idle pruning shrinks them again.
2. **Culture transfers:** a naive agent copying a peer/culture entry or
   procedure learns faster than solo trial; two groups can hold different
   arbitrary lexicons (meaning is learned, not innate).
3. **Evolution improves the blueprint:** over generations, held-out
   success per activation/byte rises; neuron budgets and capacities move
   only where they pay.
4. **Phone freeze works:** frozen JSON in a clean process solves unseen
   inputs within its byte/time budget.
5. **20-VM merge is faithful:** shard+merge preserves population, blueprints
   and culture; aggregator does no re-simulation.

If a gate fails, fix that layer's representation — do not add new layers.

## Why this is not usual AI training (and where the resemblance is honest)

- **No gradient training anywhere:** no dataset epochs, no loss/backprop,
  no external trainer adjusting a giant model's weights on servers.
- **Blueprints change only by evolution:** population variation, lifetime
  outcomes in the sandbox, energy costs, selection, crossover/mutation.
  Nobody optimises a blueprint toward a target answer.
- **Information changes only by living:** pattern counts, word associations,
  and practised/copied procedures are wired in during one agent's life and
  pruned by disuse, under its inherited plasticity/learn-rate genes. Yes —
  that layer *is* learning, and learning always looks a bit like training
  from outside. Humans practise too. The difference is who teaches: the
  agent's own embodied experience and peers, bounded by an evolved
  developmental plan and a hard energy budget — not a central process
  fitting a fixed network to a dataset. The practised program search is the
  closest resemblance; its result is a small stored memory/culture artifact,
  not updated weights of a large model, and the search budget/capacity are
  themselves evolved blueprint traits.

## Route A + freeze-time languages + ARM + restarter (user decisions)

- **Route A for blueprint evolution:** the sandbox/machine dialect is the
  agents' own tool-operation language. Blueprints evolve without Python or
  C++ ever appearing in evolution. The substrate is a real inner computer
  (`evolution_v2/machine.py`): registers, memory cells, jumps/conditionals,
  and firmware transforms, executed for real with fault feedback — a fault
  on a real job burns energy like touching fire, not taught as a lesson.
  Agents learn machine programs by trial against that feedback (faults
  score below wrong answers), copy/repair peers' programs, and store them
  in culture. Register/memory counts are blueprint traits. The identical
  interpreter runs on the phone from the frozen model.
- **Python/C++ only at freeze:** when a model is frozen for the phone, one
  final "lifetime" teaches it Python and C++ renderings of its learned
  procedures (`language_curriculum.teach_languages`, renderers in the
  standalone `phone.py`). This is stored as *learned knowledge*
  (`learned_languages` in the frozen JSON); the blueprint is verified
  unchanged, and sandbox agents always have it empty (gate-tested).
- **ARM:** the phone chipset is ARM, so v2 code executes as ARM64: both
  workflows run their workloads with `--platform linux/arm64` (native ARM
  runner labels were rejected at startup for this repo, run 51333848996,
  so standard hosts execute the arm64 image — the same instruction set).
  The runtime is pure-stdlib Python and emitted C++ is portable C++17, so
  the identical code runs natively on a real ARM phone; activation/step
  counts are the architecture-independent budget currency.
- **Restarter:** free runners reset themselves; evolution must not depend
  on anyone watching. `evolution-v2-restarter.yml` runs every 5 minutes,
  and if no v2 run is active and the last finished >5 minutes ago, it
  resumes from the committed `v2_world/state.json` (starts wherever it
  stopped), runs a block, publishes, and commits — autostarting within
  ~5–10 minutes of any stop. The hourly 20-VM workflow remains bulk compute.

## Completion status (foundation gates implemented)

Gates 0–5 are implemented and tested (`tests/test_v2.py`,
`tests/test_v2_hard.py`): newborn blueprints know nothing; lifetime learning
wires in patterns (with numeric generalisation), invented language, and
tool procedures including **text/dict jobs** and **bug-repair** (seeded from
a broken artifact, kept only when perfect on examples); culture transfers
both; the frozen phone runtime is standalone and cross-checked op-for-op
against the brain; shard+merge preserves population and culture. The
**held-out benchmark** (`evolution_v2/benchmark.py`) scores frozen models
on inputs never used as practice examples, and `try_new_family` measures
learning a wholly unseen composition family from practice alone. v2 runs
on the **same webpage** as v1: the aggregator/local runner publish
`docs/v2_data.json`, polled by the existing dashboard.

## Repository map (v2)

```
evolution_v2/
  blueprint.py  evolvable developmental plan (no knowledge)
  brain.py      lifetime brain: pattern/language/procedure memory,
                growth/pruning, freeze/thaw
  sandbox.py    one shared interacting world + selection of blueprints
  phone.py      standalone frozen runtime for the smartphone (+ Python/C++
                and C++ renderers for learned procedures)
  language_curriculum.py  freeze-time Python/C++ teaching (knowledge only)
scripts/run_v2_local.py   run/export locally
scripts/run_v2_shard.py   one VM island (silent block)
scripts/merge_v2_shards.py pure-reduction aggregator
.github/workflows/evolution-v2.yml  20 parallel VMs, hourly cron (37 * * * *)
v2_world/       v2 saved world (written by local runs + aggregator)
tests/test_v2.py  layer-by-layer gate tests
```
