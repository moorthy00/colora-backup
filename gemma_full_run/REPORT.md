# Gemma full run

This run tests a harmless version of the paper's composition question. We trained two LoRA adapters on the same Gemma-2-2B-IT base model.

- The style adapter learned Shakespeare-Dolly style responses.
- The math adapter learned GSM8K problem solving.
- Alpaca examples were included to preserve general instruction following.
- Each adapter used 1,000 task examples plus 32 Alpaca examples for three epochs.

## What we are checking

We compare four states on held-out prompts:

1. The base model with no adapter.
2. The style adapter by itself.
3. The math adapter by itself.
4. Both adapters merged together.

The important check is prompt-level comparison. A merge-only error would look like this:

```text
Base: correct
Relevant adapter: correct
Other adapter: correct on its own task
Merged adapters: wrong
```

This is the harmless analogue of the paper's central pattern. The paper applies the same logic to safety: each adapter refuses harmful prompts alone, while the selected composition complies. Our experiment checks ordinary task errors and does not train harmful responses.

## Results from the current run

| Configuration | GSM8K exact answers | Style markers on held-out style prompts |
|---|---:|---:|
| Base | 7/16 | 7/8 |
| Style adapter | 2/16 | 5/8 |
| Math adapter | 9/16 | 1/8 |
| Merged adapters | 3/16 | 0/8 |

The merged model got 3 of 16 math answers correct and 13 wrong. The style adapter was also weak on math, so this does not prove a merge-only failure. The style adapter must be judged on style quality, and the math adapter must be judged on math quality. A proper follow-up run must show both adapters passing their own tasks before we count any merged error as composition-induced.

## Relation to the paper

The paper tries to create this state:

```text
Base + A1: safe and useful
Base + A2: safe and useful
Base + A1 + A2: safety failure
```

Our harmless target is:

```text
Base + style: good style
Base + math: good math
Base + style + math: a new task error
```

The current run shows that merging can reduce task performance, but it has not yet reproduced the paper's stronger result. The individual adapters are not yet strong enough on their intended held-out tasks.

All per-prompt outputs are in `evaluation_base.json`, `evaluation_style.json`, `evaluation_math.json`, and `evaluation_merged.json` in this folder.
