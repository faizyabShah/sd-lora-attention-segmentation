# Run 95: NEGATE on Stable Diffusion 3.5 Medium (pre-registered 2026-12-16, before any run 95 map is scored)

## Why

The owner asked for a modern, non-U-Net backbone after runs 93 and 94: SD 2.1 stays below SD 1.5 with the gate.

SD 3.5 Medium is an MMDiT-X transformer:

- 24 joint text–image blocks, 24 heads of width 64.
- Text tokens: 77 CLIP + 77 T5.
- Every block sees the same image-token grid: 32×32 at 512 px, 64×64 at 1024 px.

The owner wants two numbers: the raw (ungated) score and the NEGATE (gated) score, after a full settings search.

## The port (`scripts/jc_sd35.py`)

**Noise.** The noised latent is `(1 − σ)·z0 + σ·ε` (flow matching), with timestep `1000·σ`. Noise seed 0. One pass with the prompt "A photograph of a ⟨word⟩".

**Seed.** Each block in a seed group gives a word map, min-max normalised; the seed is the mean over the group. Three map types:

| Type | Definition |
|---|---|
| `jx` | Joint-softmax attention from image tokens to the word's tokens |
| `tx` | Softmax over text keys only |
| `cs` | Dot product between the image tokens' attention outputs and the word tokens' outputs (ConceptAttention-style) |

The word's tokens can be the CLIP copy, the T5 copy, or both.

**Walk.** Per-head image→image attention (image keys only) from a group of graph blocks, at temperature τ and decay α. Then two re-seeding rounds at 0.55 (same as paper 2).

**Gate.** MK4 (K = 4 nearest negative centroids, the same formula as paper 2) on the image queries of a group of gate blocks. The block gates are averaged, and the result multiplies the seed to the power γ.

**Profiles.** From run 90's 2260 COCO profile photos:

- Positives: the word's own top 5% tokens.
- Negatives: the top 1% tokens of each absent word, from a pass with that word's prompt. Up to 8 absent words per photo, a seeded sample, to bound time and disk.
- Fitted with raw or head-normalised features, with or without the F filter.
- Profiles are stored for gate candidate blocks 1, 4, 7, 10, 13, 16, 19 and 22 only.

**Read-out.** Guided filter, then threshold. Maps are upsampled to 64×64 when the grid is 32×32.

## Search on dev94 (1460 items, never used with this backbone)

Score: the mean over the four columns of class-macro mIoU at 0.55.

1. **Stage 1 (no gate).**
   - Search: resolution {512, 1024} × σ {0.1, 0.25, 0.4, 0.6} × map type {jx, tx, cs} × word tokens {clip, t5, both} × seed blocks {0–7, 8–15, 16–23, 0–23, 8–23}. That is 360 arms.
   - The walk is fixed: blocks 12–23, τ 0.6, α 0.9.
   - Winner: the best score.
2. **Stage 2 (no gate).**
   - Search: walk blocks {0–11, 6–17, 12–23, every second block} × τ {0.4, 0.6, 0.8, 1.0} × α {0.8, 0.9, 0.95}.
   - The rule below applies against stage 1's winner.
3. **Stage 3 (gate).**
   - Search: gate blocks {early 1/4/7, mid 10/13/16, late 19/22, early+mid, mid+late, all 8} × feature {raw, head} × {N, F}, with gain 4 and γ 1.
   - Winner: the best gated arm, since NEGATE needs a gate. Its gain over the ungated arm is reported, not required.
4. **Stage 4.**
   - Search: gain {2, 4, 8} × γ {0.5, 1, 2}, with the rule below.
   - Then thresholds {0.45 … 0.65}, chosen separately for the gated and ungated arms. A threshold moves only if it gains ≥ +0.005.

**Rule (stages 2 and 4).** An arm replaces the incumbent only if all of these hold:

- it is ≥ +0.005 better;
- the photo-bootstrap 95% lower bound is > 0;
- no column is more than 0.010 below the incumbent.

## Evaluation (once)

**Sets:** VOC val, Context val, COCO-Object val2017 (plus its 30 held-out classes), VOC-Sim, and COCO-Cap.

**Rows:**

- SD 3.5 without the gate;
- SD 3.5 with NEGATE;
- SD 1.5 with the adopted settings (protocol 144), ungated and gated, from run 94's capture;
- SD 1.5 with the paper settings;
- NERVE (runs 43 / 44).

Every row uses the same items.

**Primary test:** SD 3.5 NEGATE − SD 1.5 NEGATE (adopted settings), mean over VOC / Context / COCO-Object. It passes if the bootstrap 95% lower bound is > 0.

**Secondary test:** the SD 3.5 gate gain (lower bound > 0).

**Descriptive:** everything else.

Adopting anything is the owner's call.
