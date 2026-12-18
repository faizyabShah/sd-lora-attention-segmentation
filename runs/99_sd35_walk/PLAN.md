# Run 99: SD 3.5 Medium walk graph, built differently (pre-registered 2026-12-18, before any run 99 map is scored)

## Why

Run 98 and its follow-ups (`runs/98_sd35_readout/result_seedcmp.md`) found the following:

- Before the walk, SD 3.5's seed maps are about level with SD 1.5's at each set's best threshold. They are 0.05 below on COCO.
- SD 1.5's walk adds +0.09 to +0.15. SD 3.5's walk (joint-attention image→image graph, blocks 12–23, 32 × 32 tokens at 512 px)
  adds much less. With run 98's output-space seed (W), the walk even hurts.

Runs 95 and 96 searched only that one kind of graph: joint-attention queries and keys, block groups, temperature and decay.
This run changes how the graph is built. One clear difference from SD 1.5 is resolution: SD 1.5's walk uses 64 × 64
self-attention, while SD 3.5 at 512 px gives a 32 × 32 graph. Run 95 tried 1024 px only for seed and graph together, and the
seed got worse.

The owner asked for this run.

## Fixed

- **Seed:** run 98's W, `ao.k0-clip`, blocks 7–11, σ 0.4, 512 px. That is the attention output before projection, dotted with
  the word's concept-stream output.
- **No gate.**
- **Data and scoring:** dev94 (1460 items), noise seed 0, guided filter, threshold 0.55, class-macro mIoU, mean of the four
  dev columns.

## Stage 1: graph (120 arms)

**Graph source:**
- `jq`: joint-attention image queries · image keys, per head; the current graph.
- `sa`: the image-only self-attention layer (`attn2`) that SD 3.5 Medium has in blocks 0–12, queries · keys, per head.
- `of`: cosine similarity of the image tokens' attention outputs (pre-projection), per head (24 × 64).
- `hf`: cosine similarity of the block-output hidden states (whole vector).

**Rows of each graph:** softmax(logits / τ). The logits are q·k / √d for `jq` / `sa`, and cos / 0.1 for `of` / `hf`. Graphs
are averaged over the block group.

**Grid:**

| Factor | Values |
|---|---|
| Blocks for `jq`, `of`, `hf` | g0-11, g6-17, g12-23, b7-11 |
| Blocks for `sa` | s0-12, s0-5, s6-12 |
| Graph resolution | 512 px (32 × 32) or 1024 px (64 × 64; a second pass of the same photo at the same σ, with the seed upsampled bilinearly to 64 × 64) |
| τ | 0.4, 0.6, 0.8, 1.0 |

α is fixed at 0.9 and the re-seeding threshold at 0.55.

**Incumbent:** `jq` / g12-23 / 512 / τ 0.6, which is run 98's W as evaluated.

**Rule (run 95's stage 2 rule):** the best arm replaces the incumbent only if it is ≥ +0.005 better on dev, its paired
bootstrap lower bound vs the incumbent is > 0, and no dev column drops by more than 0.010.

## Stage 2: walk constants (9 arms)

On the stage 1 choice: α {0.8, 0.9, 0.95} × re-seeding threshold {0.45, 0.55, 0.65}. Same rule, against the stage 1 choice.

## Evaluation (once; VOC / Context / COCO-Object val, VOC-Sim, COCO-Cap)

**Rows, all ungated at threshold 0.55:**
- **N**: run 99 final (W seed + new walk);
- **W**: W seed + old walk (run 98's W, same capture);
- **A**: attention-map seed + old walk (run 96's seed, same capture);
- **A + new walk** (descriptive);
- SD 1.5 no gate and SD 1.5 NEGATE (run 94 capture);
- NERVE.

**Primary:** N − W, mean over VOC / Context / COCO-Object (same capture). Passes if the bootstrap 95% lower bound is > 0.

**Secondary:** N − SD 1.5 no gate, same mean. Passes if the lower bound is > 0.

**Also reported:** N − A; the fraction of the ungated gap to SD 1.5 that is closed.

**Pre-registered recommendation (owner decides):**
- Secondary passes (SD 3.5 ungated ≥ SD 1.5 ungated) → refit and rerun the gate on SD 3.5 with this seed and walk, then Flux.
- Primary passes only → report the narrowed gap; the next step is the owner's call.
- Primary fails → the walk graph does not explain the gap; stop SD 3.5 and report backbones as a limitation.

Everything else is descriptive. If stage 1 keeps the incumbent, stage 2 still runs and the evaluation still runs as specified.
