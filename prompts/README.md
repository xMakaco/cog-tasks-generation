# Prompts for LLM-generated dialogues

Each `.txt` file is one prompt. All four currently contain the placeholder `[PROMPT HERE]`. `cogtasks llm-render` refuses to call a model while any of them still does; `--dry-run` works anyway.

## How a dialogue is generated

The LLM rewrites the template dialogue (the `conversational` rendering of the same item) **turn by turn**:

- **Guide turns:** one call each. System prompt: `guide_system.txt`. User message: `guide_turn.txt`.
- **Navigator turns:** one call each. System prompt: `navigator_system.txt`. User message: `navigator_turn.txt`.

Every call is single-turn: the dialogue so far is passed in as text via `$history`. Each turn is validated as soon as it is written and regenerated if it fails, up to `--max-turn-attempts` times.

## Variables

Variables are written `$name`; a literal dollar sign is `$$`. A prompt may use only the variables listed for it. Anything else raises an error, which is what keeps the map away from the navigator.

| Variable | Value | guide_system | guide_turn | navigator_system | navigator_turn |
|---|---|:-:|:-:|:-:|:-:|
| `$guide`, `$navigator` | speaker names (default `A`, `B`) | ✓ | ✓ | ✓ | ✓ |
| `$aside_condition` | name of the aside condition | ✓ | ✓ | ✓ | ✓ |
| `$min_asides`, `$max_asides` | allowed aside sentences in the whole dialogue (guide asides plus navigator sentences after the first) | ✓ | ✓ | ✓ | ✓ |
| `$map_json` | the map exactly as the environmental framing shows it | ✓ | ✓ | | |
| `$template_transcript` | the full template dialogue (`A: …` / `B: …` lines) | ✓ | ✓ | | |
| `$n_rooms` | number of rooms | ✓ | ✓ | | |
| `$n_guide_turns` | number of guide turns | ✓ | ✓ | | |
| `$history` | dialogue generated so far (empty at the start) | | ✓ | | ✓ |
| `$template_turn` | the template guide turn to rewrite now | | ✓ | | |
| `$turn_number` | 1-based index of this guide turn | | ✓ | | |
| `$guide_turn` | the guide turn just generated | | | | ✓ |

The route question is never available to any prompt, so the model cannot hint at the answer.

## What the validator accepts

Prompts should steer the model towards text that passes; anything else is rejected and regenerated. Details are in `src/cogtasks/validation/`.

**Guide turns:**
- Room names exactly as given (case included). No rooms outside the map, and no unnamed room references ("the next room").
- Only the words north, south, east and west for directions; no "upstairs", "to the left", "northeast".
- Each passage stated once, in its own template turn. Name the room being described *before* its passages. After that, every direction must be paired with one room ("north leads to the Hall", "if you head west, you reach the Bar"). Never write "the Kitchen is east of the Hall"-style sentences.
- No negation in sentences that mention rooms or directions.

**Navigator turns:** no room names, directions or room references at all. The first sentence is the acknowledgement; any further sentences count as asides.

**Everywhere:**
- No distance or route words (far, near, close to, path, route, shortest, steps, …).
- No spatial relations (behind, next to, between, …).
- No numbers, except the room count in the room-list turn.
- The number of asides must fit the aside condition (`--min-asides` / `--max-asides`).
