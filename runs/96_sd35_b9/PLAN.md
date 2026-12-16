# Run 96: SD 3.5 Medium seeded from block 9 (pre-registered 2026-12-16, before any run 96 map is scored)

## Why

Run 95 failed: SD 3.5 NEGATE was −0.145 below SD 1.5 NEGATE, and even ungated SD 3.5 was below ungated SD 1.5.

Two published findings suggest that run 95's seed search was too coarse:

- **Seg4Diff** (arXiv 2509.18096) reports one "semantic grounding expert layer" in SD 3 and SD 3.5: block 9. Most other blocks mostly encode position. Run 95 only tried block groups, and picked the mean over all 24 blocks.
- **Attention sinks.** In SD 3's joint attention, sinks sit on text positions such as padding and special tokens (arXiv 2605.09313). GoCA (CVPR 2026, arXiv 2603.06178) drops special tokens before reading cross-attention.

The owner asked to try SD 3.5 again with block 9 seeds.

## What changes (`scripts/jc_sd96.py`, built on run 95's `scripts/jc_sd35.py`)

Only stage 1's seed options change. Everything else is exactly as in run 95: the walk, gate, profiles, fits, stages 2–4, their rules, the thresholds, dev94, the evaluation sets, and noise seed 0.

**Seed blocks (eligible):**

- 8, 9 and 10 as single blocks. Blocks are numbered from 0, so this covers both readings of "block 9".
- Blocks 8–10 averaged.
- All 24 blocks averaged (run 95's pick).

**Seed types:**

- `jx`, `tx` and `cs`, as in run 95.
- **New:** `jn` and `tn`. These are `jx` and `tx` with the text keys restricted to the prompt's content tokens ("A photograph of a ⟨word⟩"). The CLIP start token, the end tokens and all padding are dropped as likely sinks.

**Stage 1 grid:** resolution {512, 1024} × σ {0.1, 0.25, 0.4, 0.6} × type {jx, tx, jn, tn, cs} × tokens {clip, t5, both} × the 5 seed-block options above. That is 600 eligible arms, scored with the same walk as run 95's stage 1 (blocks 12–23, τ 0.6, α 0.9). The winner is the best score, as in run 95.

**Diagnostic (not eligible):** every single block 0–23 at 512 px, σ 0.4, both tokens, for `jx` and `tx`. This gives a per-block profile to check the block 9 claim on our data.

## Evaluation (once)

**Sets:** the same as run 95.

**Rows:**

- run 96 settings without the gate, and with NEGATE;
- run 95's final settings without the gate, recomputed in the same capture (run 95's maps were deleted);
- SD 1.5 adopted settings, ungated and gated (run 94 capture);
- NERVE.

**Primary test:** run 96 NEGATE − SD 1.5 NEGATE (adopted), mean over VOC / Context / COCO-Object. It passes if the bootstrap 95% lower bound is > 0.

**Secondary 1:** run 96 no gate − run 95 no gate, in the same capture. It asks whether block 9 and sink-free seeds helped SD 3.5. It passes if the lower bound is > 0.

**Secondary 2:** run 96 gate gain (lower bound > 0).

**Descriptive:** everything else, including the per-block diagnostic.

Adopting anything is the owner's call.
