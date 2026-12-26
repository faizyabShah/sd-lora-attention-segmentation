# Run 108: SDXL base-map and gate lab, then one evaluation (pre-registered before any number)

Owner request (2026-12-26): improve SDXL's base map first, with ideas from other work and our own ablations, and alongside
it find what the gate can read to work better on SDXL. Code: `scripts/jc_xl108.py`; chain: `submit.sh`.

## Why (from `diag.md`, descriptive, run 107's saved scores)

- SDXL's map ranks pixels worse than SD 1.5's even with a per-item oracle threshold: seed VOC 0.619 vs 0.650,
  Context 0.327 vs 0.393, COCO 0.468 vs 0.525. The fixed threshold is not the problem (the best single threshold is within 0.003 of 0.55 after the walk).
- No gate: SDXL wins large objects (VOC > 30% area +0.075) and loses small ones (< 2% −0.047) and stuff (snow, ceiling, floor).
- The walk helps SDXL less (Context oracle +0.01 vs +0.03 on SD 1.5).
- Gate: on large Context items SD 1.5's gate adds +0.28, SDXL's +0.13.

## Design

Base **C** = run 107's ungated choice `t200|T5|goca|we|all|tau0.8|a0.8` (1024 px). **G** = run 107's gate (T5 blocks,
run 107 fits, gain 8, gamma 1, on the seed). Scoring as runs 94 / 107: dev94 (1,460 items), class-macro mIoU at 0.55
with the guided filter, mean of the four columns, column guard 0.010, margin 0.005.

### Phase A: base map (ungated, one factor at a time from C)

| Factor | Levels (C in bold) | Source of the idea |
|---|---|---|
| px | 768, **1024**, 1280 (low blocks 24 / 32 / 40; graph 48 / 64 / 80) | small objects; SDXL Attend-and-Excite (ODC) uses the 32 × 32 layers |
| tok | **we**, e (end token only), wpad (word + end + padding), wmid (prompt "A photograph of a {w} in the scene.", word … end token) | CLIP is causal; word meaning spreads to later tokens (Follow the Flow) |
| enc | **both**, L (keys from CLIP-L only), G (keys from OpenCLIP-bigG only) | ours: SDXL concatenates two encoders; keys split exactly (to_k has no bias) |
| ns | **1**, 4 noise draws averaged (graph from draw 0) | ours: noisier SDXL maps |
| graph | **t200 attention graph**, t100 / t50 graph pass, fx64 (cosine graph on up_blocks.1 attn1 outputs, tau 0.05 / 0.1), fx32 (last down_blocks.2 attn1 output at 32 × 32 added to the 64 × 64 graph, tau 0.1) | DiffCut (encoder self-attention features); ours |
| head | **GoCA weights**, fitT5 / fitL60: class-agnostic logistic head weights over the per-item z-scored head maps (T5: 100 heads; all 60 low blocks: 1,200 heads) | ours; fitted on **fit108**, fresh labelled train photos (80 VOC, 80 Context, 100 COCO; disjoint from dev94, earlier labs and run 90's profile photos; no held-out-30 classes) |

**Rule A:** per factor, the best level that is ≥ 0.005 above C on dev and passes the column guard is picked; **A\*** = C
with every picked level (A\* = C if none). A\* itself is first scored in phase B.

### Phase B: gate (on A\*)

- Sources: **T5** (run 107 fits), **T5t100** (T5 queries from a t = 100 pass), **U1** (6 up_blocks.1 cross-attention blocks, 64 × 64),
  **D1** (4 down_blocks.1 blocks, 64 × 64), **T5U1** (mean of T5 and U1). New fits: run 94's recipe (head MK4, p5q1F, K 4)
  from a new SDXL profile pass over run 90's 2,260 COCO profile photos (15 new block × t labels).
- Positions: on the seed (gamma 1, run 107), after the walk (gamma 0.5, 1), both (gamma 1). Gain 8.
- Also: A\* ungated (reference), C ungated, C + G (run 107), an oracle gate (0.1 + 0.9 × true mask, seed / post; bound, not eligible),
  and the gate AUC of every single block (object vs rest at 64 × 64), descriptive.
- **Rule B:** best gated arm (oracle excluded) with no column more than 0.010 below A\* ungated (else best gated arm, flagged); then the threshold
  rule of run 107 (another threshold only if ≥ 0.005 better).

### Evaluation (once)

VOC val, Context val, COCO-Object val, VOC-Sim, COCO-Cap (run 107's items). Arms run 107 n / g (C, C + G) and run 108 n / g
(A\*, rule B choice) in **one capture per item**; SD 1.5 run 94 rows from `jc_sd94/sd15/eval` (separate capture, same items).

## Tests (mean over the three real sets; photo / image bootstrap 2,000)

- **Primary:** SDXL NEGATE (run 108) − SD 1.5 NEGATE (run 94): non-inferiority, lower bound > −0.010.
- Secondary 1: SDXL NEGATE run 108 − run 107 (same capture): lower bound > 0.
- Secondary 2: SDXL no gate (run 108) − SD 1.5 no gate: lower bound > −0.010.
- Secondary 3: SDXL gate gain (run 108): lower bound > 0.

## Readings (fixed now)

| Outcome | Reading |
|---|---|
| Primary passes | SDXL NEGATE matches SD 1.5; usable as the second backbone. |
| Primary fails, secondary 1 passes | The lab improved SDXL, but it stays below SD 1.5. |
| Secondary 1 fails | No lab change transfers from dev to the benchmarks. |
| A\* = C | None of the base ablations helps; the seed gap is not in px, tokens, encoders, noise, graph or head weights. |
| Oracle gate ≫ best gate on dev | The gate's features, not the seed, limit the SDXL gate (descriptive). |

Phase A and B are a lab: their dev numbers are in-sample and descriptive; only the evaluation is a test.

## Compute

hcap 2 GPU shards (~700 items); devA 4 shards (9 passes per item); profile pass 2 shards (2 passes per photo, 2,260 photos;
~25 GB of queries, deleted on the owner's yes); devB 4 shards; evaluation 20 shards. GPUs erdos, wald, renyi (not neumann), up to 4 at a time.
