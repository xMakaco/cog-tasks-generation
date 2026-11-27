# cog-tasks-generation

Generator of map-based task instances for training and testing construct specialists on planning (P), world-state tracking (W) and agent-state tracking (A). Every instance is rendered in two framings that carry the same information:

- **environmental**: the map as a JSON graph;
- **conversational**: the map described in a dialogue between a guide (A) and a navigator (B). The model either reads the transcript as an observer or takes part as the navigator.

Implemented so far: cell **(1,0,0)**, shortest route between two rooms on a fully known map.

## Setup

```bash
uv venv && uv pip install -e ".[dev,azure]"   # LLM backends: azure (OpenAI on Azure) and/or anthropic
.venv/bin/pytest
```

## Usage

```bash
cogtasks generate --n 100 --seed 42 --out data/route.jsonl \
    --rooms 8 --extra-passages 1 --min-length 3 \
    --renderers environmental conversational conversational-participant
cogtasks stats data/route.jsonl     # surface statistics per rendering
```

Each JSONL record is one rendering of one skeleton. Renderings of the same skeleton share `skeleton_id`, `world`, `facts`, `query`, `gold`, `cell` and `difficulty`; `messages` holds the chat-format prompt. Use `cogtasks.dataset.load_instance(record)` and `task.score(instance, answer)` to score model outputs.

## LLM-generated conversational renderings

As well as the template dialogues, the conversational framing can be rendered by two LLM agents: a guide who sees the map and a navigator who doesn't. Each agent rewrites the template dialogue of the same item turn by turn. Every dialogue is checked programmatically against the item's facts, and only exact matches are kept. The template dialogue stays in the dataset as the control.

```bash
# 1. write the prompts in prompts/*.txt (see prompts/README.md); until then only --dry-run works
# 2. credentials, Azure OpenAI:
#      export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
#      export AZURE_OPENAI_API_KEY=...
#      export OPENAI_API_VERSION=<the API version your resource supports>
#    or Anthropic: export ANTHROPIC_API_KEY=...
cogtasks generate --n 100 --seed 42 --out data/route.jsonl --renderers environmental conversational
cogtasks llm-render --in data/route.jsonl --out data/route_llm.jsonl \
    --provider azure-openai --guide-model <deployment> --navigator-model <deployment> --effort medium \
    --perspectives observer participant --min-asides 0 --max-asides 0 --limit 5   # start small
cogtasks validate --in data/route_llm.jsonl            # checks 1-6: acceptance, fact precision/recall/Jaccard
cogtasks validator-selftest --n 100                    # check 7: clean dialogues pass, planted errors caught
cogtasks audit-sample --in data/route_llm.jsonl --out data/audit.csv --n-per-stratum 10   # check 8
cogtasks audit-bound --n 200 --errors 0                # error-rate bound after the audit
```

- **Providers:** `--provider azure-openai` (OpenAI models such as GPT-5.5 on Azure) or `anthropic` (the default).
  - With Azure, `--guide-model` / `--navigator-model` are your **deployment names**, and `--effort` is passed as `reasoning_effort`.
  - With Anthropic, they are model ids (default `claude-opus-5-5`), and server-side refusal fallback is on.
  - With either provider, a refusal, a content-filter block or a truncated output counts as a failed attempt and is retried.
- **Cache:** every raw response goes to `data/llm_cache.jsonl`. Re-running the same build reuses it, so a built dataset reproduces at no cost.
- **Failures:** skeletons with no valid dialogue after all attempts go to `<out>.failures.jsonl`, with every rejected attempt and its violations. Drop those skeletons from every framing before comparing framings.
- **Records:** each record stores the dialogue, the validation report, the rejected attempts, the model names and the prompt hashes (`render_meta.prompt_hashes`). Variants are named `conversational-llm-<aside condition>`, with `-participant` appended for the participant perspective.
- **Dry run:** `--dry-run` echoes the template turns instead of calling a model. It tests the whole pipeline without keys or finished prompts.

## Architecture

```
GridMap (core/world.py)                  rooms on a grid + passages; movement, all shortest routes
  ^ generate_map (core/generation.py)    seeded; spanning tree + extra passages for cycles
Task (tasks/)                            chooses what to reveal, ask and expect
  -> TaskInstance                        framing-neutral: facts, query, gold, difficulty
       facts/query/gold: core/ir.py      typed records (RoomInventory, Passage, RouteQuery, RouteGold)
Renderer (render/)                       formats a TaskInstance for one framing; adds no content
  render/shared.py                       text shared verbatim across framings (rules, question, answer format)
dataset.py                               seeds -> skeletons -> one record per renderer; JSONL; load for scoring
validation/                              programmatic checks of conversational renderings against the facts
  lexicon.py                             closed vocabulary, blocklists, room/direction mention finding
  checks.py                              checks 1-6 (triage, vocabulary, leaks, alignment, round trip, asides)
  selftest.py                            check 7: clean dialogues and planted-error mutations
  audit.py                               check 8: stratified audit sheet, exact error-rate bound
llm/                                     LLM dialogue generation
  client.py                              LLMClient protocol; Anthropic, dry-run echo, JSONL cache
  prompts.py                             prompt files and the variables each may use
  generator.py                           turn-by-turn two-agent generation with per-turn validation/retry
  pipeline.py                            records in -> LLM-rendered records + failures out
```

Rules the design relies on:

1. **Tasks never write prompt text.** They emit IR records; renderers only format them. `tests/test_render.py` parses every rendering back into facts and checks that they match the instance's facts exactly.
2. **The question and answer format are shared verbatim** (`render/shared.py`). Only the presentation of the facts differs between framings.
3. **Parsing and scoring live in the task**, because the answer format is the same in every framing.
4. **Seeding is per instance.** Each skeleton has its own seed, and each renderer gets its own rng derived from that seed and the renderer key. Adding a framing never changes the others.

## Extending to new cells

For example, (0,1,0) fog of war:

1. **New facts/queries/gold** in `core/ir.py` (or in the task module, as `RouteGold` is), e.g. `Move(agent, direction)` and `Observation(agent, room, exits)`, each a frozen dataclass with `@register` and a unique `type_name`.
2. **New core logic** if needed, e.g. `core/observation.py` (what an agent perceives in a room) and `core/knowledge.py` (an agent's accumulated knowledge along a trajectory). Keep these task-agnostic, so (0,1,0), (0,0,1) and the combined cells can share them.
3. **A Task subclass** in `tasks/`, decorated with `@register_task`, with a `demand`, `build()` and `score()`.
4. **Renderer handlers.** Renderers dispatch on the fact's `type_name`: add `_add_<type_name>` to `EnvironmentalRenderer` and `_say_<type_name>` to `ConversationalRenderer`. Add the query's text to `render/shared.py`. A missing handler raises `UnsupportedFact`, so nothing is dropped silently.
5. **Extend the inverse parsers** in `tests/test_render.py` for the new facts, so the information-equivalence test keeps covering everything.
