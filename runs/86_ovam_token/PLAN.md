# Run 86: NEGATE with OVAM's optimized token (owner request, 2026-12-04)

JC's comment 5 notes that Table 1 still lacks NEGATE with OVAM's optimized token. OVAM + token optimisation is in Table 1 (82.5 / 69.2, quoted from OVAM). This run measures NEGATE when the class word is replaced by OVAM's released token.

This is **descriptive**: one row for Table 1. It is not a method change. Whatever comes out, NEGATE stays word-based and training-free. The token is trained on one annotated mask per class, so the row belongs to the "1 mask" group.

## Images

All annotated images of the generated benchmarks:
- VOC-Sim: 490 images;
- COCO-Cap: 707 images, split by whether the word is in the prompt (465 / 242).

These are the paper's run 66 regenerations, with the same split and the same half-split gate profiles.

## Token

- **Source:** OVAM's released VOC token per class (`configs/ovam/tokens_VOC.npy`). All 20 classes of both benchmarks are covered. COCO-Cap uses the same VOC tokens, as OVAM did.
- **Form:** the one used in this project before (runs 15 and 33):
  - attribution keys [⟨SoT⟩, token], softmax over those two keys;
  - conditional query, head mean;
  - the uniform mean over the 31 recorded calls of the 11 selected cross-attention modules.
  - The word column's seed is formed the same way, so the two columns differ only in the text query.

## Arms (one regeneration per image; `scripts/jc_d186.py`)

| Arm | Query | Gate |
|---|---|---|
| `u-` | class word | no |
| `uL` | class word | yes (= paper 2's NEGATE, run 66) |
| `t-` | OVAM token | no |
| `tL` | OVAM token | yes, the same gate as `uL` |

- **The gate depends only on the queries**, so the word and token columns share it.
- **Propagation and read-out:** R2, edge-aware filter, threshold 0.55 (paper 2's generated recipe, run 66's graph from the generation).

## Reported

- **mIoU:** per arm, R2 + filter (primary) and R2 raw, for VOC-Sim, COCO-Cap, and COCO-Cap split by word in / not in the prompt.
- **Differences, each with a 95% paired image bootstrap (2,000):**
  - token − word, gated and ungated;
  - gate gain with the token and with the word.
- **Table 1 row:** "NEGATE + OVAM token (1 mask)" = `tL`, R2 + filter.

## Checks

- **Smoke:** 2 images per set, tag `_smoke`.
- **Reproduction:**
  - On the first image of each shard, the word maps (`u-`, `uL`) and the image are compared with run 66's capture.
  - Run 66 ran on renyi (A100); the capture runs there when free.
  - Set-level: `uL` R2 + filter must match run 66 (0.813 / 0.744) within 3e-3 on the same GPU type. On another GPU type the regeneration differs and the comparison is descriptive.
