# Run 106: GoCA's read-out as the Flux base map, NEGATE on top (pre-registered 2026-12-24, before any run 106 map exists)

## Why

Runs 101–105 showed that, on Flux, both pieces fall short (classes-given setting, VOC / Context / COCO-Object):

- **Base map.** Our ungated Flux map is not better than SD 1.5's (VOC 62.4 vs 64.0). GoCA reports that plain averaging of
  attention maps does not scale to bigger models. It fixes this with block weights derived from the model and with a
  rescaling by the special-token mass.
- **Gate.** It adds only +0.6 on Flux (run 105) vs +7.0 on SD 1.5.

The owner said "yes, run 106" on 2026-12-24 and asked to fit it on the free GPUs (renyi is busy).

**Caveat on GoCA's own numbers.** Their released captions cover VOC 2012 *train* photos (1,464; Context 964 of those) and
COCO val2017. Their prompts are GPT-4o captions that list extra background words, and they sweep a background offset.
So their 70.7 (Flux, VOC) is not on our photos or with our prompts. We port only their read-out (block weights +
rescaling), which needs no captions and no labels.

## Hardware (V100 port)

- erdos and wald V100s (16 GB). FLUX.1-dev in bf16 with block-level group offload (weights stream from CPU).
- Test (job 274144): 12 s per forward, 7.4 GB peak. The ungated map matches run 105's A100 maps at correlation 0.98–1.00,
  not bitwise. All run 106 arms come from the V100 capture. Comparisons with runs 100–105 (A100) are descriptive only.

## What is fixed

- Prompt: "A photograph of a {word}", one pass per (photo, class) item, as runs 100–105.
- Walk: run 100's d0–18 joint q/k graph (τ 0.8), R2 (α 0.8, re-seed 0.55), guided filter, threshold 0.55.
- Gates: no re-fit and no gain/γ search.
  - `g103` = run 103's chosen gate (s0 q, walk positives, absent-word negatives, F, gain 4, γ 1);
  - `g105` = run 105's chosen gate (s0 o, ctx negatives, F, gain 2, γ 0.5).

## Read-outs (`scripts/jc_flux106.py`)

All from one pass per item and σ:

- `ours`: run 100's seed (text-only softmax, single blocks 0–18, min-max mean).
- `gfull` (GoCA, `config_model_flux.py`):
  - per block, the head-mean joint-softmax image→text map, post-RoPE, all 57 blocks;
  - block weight = ⟨softmax(o oᵀ/√d) of block s8's attention output (their block 27), the block's head-mean
    image→image map⟩, clamped ≥ 0 and normalised;
  - weighted sum, clamp, per-pixel sum-1 over the 512 tokens;
  - word = mean of its tokens, divided by the special-token mass (eos, pad, lone '▁');
  - 5 × 5 Gaussian blur, min-max.
- `gunif`: as `gfull`, uniform block weights.
- `gnores`: as `gfull`, without the special-token division.

σ ∈ {0.5 (ours), 0.15 (GoCA's t = 150)}.

## Search on dev94[::2] (730 items), one stage

- Arms: σ {0.5, 0.15} × read-out {ours, gfull, gunif, gnores} × gate {none, g103, g105} = 24 arms in one capture.
- Score: class-macro mIoU at 0.55, mean of the dev columns (run 101's scorer).
- Rule: the best gated arm wins (NEGATE needs a gate). It fixes the σ, the read-out and the gate. The Flux "no gate" row
  for evaluation is the same σ and read-out without the gate.
- A dev read-out table (each arm vs `ours`, σ 0.5, no gate, with bootstrap lower bounds) is reported in full.

## Evaluation (once, run 101's protocol and code)

- Same photos and items as runs 100–105: VOC all; Context and COCO-Object 1,000 photos each. Both arms come from one pass
  per item on a V100.
- Classes-given (GoCA) setting: per-pixel argmax over the photo's classes, background below the threshold, semantic mIoU
  incl. background, void excluded. SD 1.5 rows from run 100 part A. Photo bootstrap (1000).

**Primary test:** Flux NEGATE (run 106) − SD 1.5 NEGATE, at 0.55, mean of the three sets. It passes if the 95% lower
bound is > 0.

**Secondary test:** Flux NEGATE − Flux no gate (same read-out), same rule.

**Descriptive:**

- non-inferiority reading: is the lower bound of the primary > −1.0?
- run 106 − run 105 Flux rows (separate captures, A100 vs V100);
- our usual per-item scoring.

## Readings, fixed now

| Outcome | Reading |
|---|---|
| Primary passes | With GoCA's read-out, Flux NEGATE beats SD 1.5 NEGATE: the stronger model pays off. |
| On dev, a GoCA read-out beats `ours` ungated by ≥ 0.01, but the primary fails | Better Flux base map; the gate is still the gap. |
| No GoCA read-out beats `ours` on dev | GoCA's read-out does not explain the gap in our setting (prompts, photos, threshold sweep may). |

## Compute

- Dev: 730 items × 2 σ at about 15 s per item and σ → about 6 V100-hours (4 shards).
- Evaluation: 10,360 items at about 15 s → about 43 V100-hours (9 shards). Jobs queue for any free V100 on erdos or
  wald. About 12–24 h end to end, depending on free GPUs.
- No profile dump: only maps (fp16) and counts are written.
