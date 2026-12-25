# Run 107: SDXL NEGATE comparable to SD 1.5 NEGATE (pre-registered, written before any number)

Code: `scripts/jc_xl107.py`. Chain: `submit.sh` (smoke: `smoke.sh`).

## Why

The owner stopped the Flux work (runs 100–106) on 2026-12-25. They want one stronger backbone where NEGATE has:

- a base (ungated) result comparable to SD 1.5's;
- a real gate gain on top.

SDXL today (run 79 settings, usual scoring) is far below SD 1.5. The gate gain already matches, but the base does not:

| | VOC | COCO, 20 VOC classes | COCO, 60 other classes |
|---|---:|---:|---:|
| SD 1.5, no gate | 0.650 | 0.508 | 0.482 |
| SD 1.5, NEGATE | 0.749 | 0.600 | 0.505 |
| SDXL, no gate | 0.550 | 0.409 | 0.378 |
| SDXL, NEGATE | 0.649 | 0.505 | 0.427 |

The SDXL gate gain is +0.099 / +0.096 / +0.049. Run 88 located the gap:

- **The seed:** −0.08 VOC and −0.10 COCO against the SD 1.5 seed walked on the same graph.
- **The graph:** only −0.02.
- **The word mass:** the word takes about 10× more attention than on SD 1.5 (0.12 vs 0.012), everywhere in the photo. So the raw map has less contrast (seed AUROC 0.91 vs 0.93).

Run 76 searched only coarse SDXL seed options: level subsets, first vs all blocks, t, and input size. Nobody has searched these:

- head aggregation;
- token read-out;
- block families within the 32 × 32 level;
- SD 1.5's current gate recipe (run 94) refit on SDXL.

## Data

**Development:** dev94, as is (`/home/shafa/sg_comp/jc_sd94/dev94`).
- 1,460 items from train photos.
- Columns: voc, coco, context, coco60d.
- coco60d holds only the 30 dev classes of COCO's 60 other classes. The 30 held-out classes are never developed on.
- SDXL has never been developed on dev94.

**Test sets:** run 94's, scored once at the end.
- Real: VOC val, Context val and COCO val2017 (run 44 primary items).
- Generated: VOC-Sim and COCO-Cap.

**Profile photos:** run 90's 2,260 COCO train2017 photos, the same profile photos as SD 1.5's run 94 gate.

## Pipeline (fixed parts)

- SDXL base 1.0 (fp16), the same pass as runs 76 and 79:
  - 1024 px;
  - fixed noise (seed 0), no guidance;
  - prompt "A photograph of a {word}";
  - micro-conditioning (1024, 1024, 0, 0, 1024, 1024).
- Seed blocks: the 60 cross-attention blocks of the 32 × 32 level (down_blocks.2, mid_block, up_blocks.0). The 64 × 64 level hurt in run 76.
- Walk: R2 (two re-seeding rounds at 0.55, 60 steps), then the guided filter.

## Stage 1: seed (ungated)

**Walk:** run 79's (first block of each up_blocks.1 transformer, τ 0.6, α 0.9).

**Arms:** 216 = 3 × 8 × 3 × 3.

- **t:** 50, 100, 200.
- **Block family (8):**

  | Family | Blocks |
  |---|---|
  | L60 | all 60 (run 79) |
  | D2 | down_blocks.2 |
  | MID | mid_block |
  | U0 | up_blocks.0 |
  | MU | mid + up0 |
  | DM | down2 + mid |
  | U0a0 | up_blocks.0.attentions.0 |
  | T5 | run 77's five gate blocks |

- **Head aggregation (3):**
  - mean (run 79);
  - hmm: each head's map min-maxed before the mean, so heads with flat high word mass do not dominate;
  - goca: GoCA's per-pixel head weights (run 78 code).
- **Token read-out (3):**
  - w: word tokens (run 79);
  - we: the word's map averaged with the end token's map;
  - rt: the word's probability divided by 1 − the start token's probability (renormalised over the text tokens).

**Incumbent:** run 79's seed, `t100|L60|mean|w|first|tau0.6|a0.9`.

## Stage 2: walk (ungated)

Starts from stage 1's choice. 18 arms:

- **Graph:**
  - first;
  - all: the six up_blocks.1 blocks;
  - fl32: the head-mean of first, averaged with a 32 × 32 head-mean graph from the first block of each up_blocks.0 transformer (as run 93's up3up2).
- **τ:** 0.6, 0.8, 1.0.
- **α:** 0.8, 0.9.

## Stage 3: gate

**Profiles:** run 94's SD 1.5 recipe refit on SDXL.
- A new SDXL profile pass at stage 1's t over run 90's 2,260 photos, one pass per photo with its own word.
- For each word, the top 5% of image tokens (own word) or the top 1% (absent words). Absent words are attended through their own padded prompt's keys (jc_trio.class_keys).
- Head-normalised MK4, p5q1F, K 4.
- 12 profile blocks:
  - run 77's T5;
  - mid blocks 0 and 9;
  - up0.a1 block 5;
  - up0.a2 blocks 0 and 5;
  - down2.a1 blocks 0 and 9.

**Gate:** applied to the min-maxed seed (run 79's placement): seed × gate^γ, then min-max.

**Arms:** 54 = 6 × 3 × 3.
- **Source:**
  - T5;
  - MID;
  - U0;
  - D2;
  - MU: mid + up0;
  - ALL: the 12 profile blocks.
- **Gain:** 2, 4, 8.
- **γ:** 0.5, 1, 2.

Run 79's own gate is a descriptive reference arm, scored only if t = 100.

## Selection rules (fixed now)

**Score:** class-macro mIoU at 0.55 with the guided filter, mean of the four dev columns.

**Stages 1 and 2:**
1. Take the best arm whose dev columns are all no more than 0.010 below the incumbent's.
2. It replaces the incumbent only if it scores at least 0.005 higher. Otherwise the incumbent stays.

**Stage 3:**
1. NEGATE needs a gate, so take the best gated arm whose columns are all no more than 0.010 below the ungated stage 2 choice.
2. If no gated arm passes that guard, take the best gated arm and flag it.
3. Then check the threshold on the chosen arm (0.45–0.65). Use the best threshold if it beats 0.55 by at least 0.005.

## Evaluation (once)

**Arms:** four, one capture per item.
- run 79 ungated;
- run 79 NEGATE (run 77's T5 gate on the seed);
- run 107 ungated;
- run 107 NEGATE.

**Scoring:** run 66's scorer (jc_d166, guided filter).

**SD 1.5 rows:** run 94's settings, from run 94's capture of the same items (`jc_sd94/sd15/eval`, threshold 0.55). The backbones are necessarily separate captures. The bootstrap is over photos on the shared items.

## Tests (fixed now)

**Primary:**
- SDXL NEGATE (run 107) − SD 1.5 NEGATE (run 94), mean over VOC, Context and COCO-Object.
- **Non-inferiority:** passes if the 95% lower bound is > −0.010.
- Superiority (lower bound > 0) is reported too.

**Secondary 1 (good base):**
- SDXL no gate (run 107) − SD 1.5 no gate (run 94), same mean.
- Passes if the lower bound is > −0.010.

**Secondary 2 (gate works):**
- SDXL gate gain (run 107 NEGATE − no gate).
- Passes if the lower bound is > 0.

**Descriptive:**
- SDXL gain − SD 1.5 gain;
- run 107 − run 79;
- every subset (VOC classes, 30 dev / 30 held-out classes);
- the generated sets.

## Readings (fixed now)

| Outcome | Reading |
|---|---|
| Primary and both secondaries pass | SDXL matches SD 1.5 with a working gate; usable as the second backbone. |
| Secondary 1 passes, primary fails | The seed fix worked; the gate on SDXL is now the gap. |
| Secondary 1 fails, stage 1 gains ≥ 0.02 on dev | The seed improved but not enough; SDXL's base stays below SD 1.5. |
| Stage 1 keeps run 79's seed | None of these seed read-outs fixes SDXL's contrast; the gap is not in how we read the maps. |

## Compute

- **Dev stages:** 1,460 items. Stage 1 takes 3 passes per item; stages 2 and 3 take 1 each. 4 GPU shards per stage.
- **Profile pass:** 2,260 photos, 4 GPU shards. It writes queries for 12 blocks, about 25–30 GB, which will be deleted on the owner's yes.
- **Fits:** CPU, 4 jobs.
- **Evaluation:** about 35,000 items in 20 GPU shards (VOC 2, Context 10, COCO 5, VOC-Sim 1, COCO-Cap 2).
- **GPUs:** erdos, wald and renyi (not neumann), up to 4 at a time. V100 and A100 maps differ at about 1e-2. Every compared SDXL arm shares one capture per item.
