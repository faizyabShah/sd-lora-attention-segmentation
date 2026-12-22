# Run 102: why NEGATE's gate fails on Flux (exploratory diagnostic; written 2026-12-22, before any run 102 measurement)

Run 101: the gate adds +0.1 [−0.5, +0.8] on Flux (GoCA setting) and +1.0 under our usual scoring. On SD 1.5 it adds about +10. The owner asked why: wrong layers, or the wrong way?

This run is **diagnostic only**:

- dev94[::2] (730 items, the dev of runs 100/101);
- the measurements use the truth masks;
- nothing here selects a method;
- any fix it suggests needs its own pre-registered test on fresh data.

## Measurements (`scripts/jc_d102.py`)

SD 1.5 uses paper 2 settings (run 94 `new-n` / `new-g`). Flux uses run 101's arms. Every map goes through the backbone's own R2 walk, guided filter and threshold 0.55.

**1. Headroom.** The final dev score for six cases:

- ungated;
- gated;
- three oracle seeds:
  - the seed kept only on the object (a perfect gate);
  - the seed with other annotated objects removed;
  - the seed with background removed.

False positives are split into those on other annotated objects and those on background, and false negatives are counted. This shows whether Flux's errors are false activations (what the gate removes) or something else.

**2. Seed mass.** The share of the ungated and gated seed that falls on the object, on other objects, and on background.

**3. Gate map quality.** AUC of the gate (0.5 = chance) for:

- object vs other objects;
- object vs background;
- among high-seed tokens (ungated seed ≥ 0.4), object vs not object. This is the gate's actual job.

It is measured for the gate used, and for every Flux gate block × feature × N/F variant and every SD 1.5 8×8 / 16×16 module.

**4. Layer scan (label-using upper bound).** Every Flux block (19 double + 38 single) × feature: query and key before RoPE, and attention output. SD 1.5's 8×8 and 16×16 modules are scanned too.

- Prototypes: leave-one-out class prototypes of object tokens and of false-activation tokens (high seed, not object), from the other dev items of the class.
- Scores: AUC among high-seed tokens of cos(object prototype) and of cos(object) − cos(false activation), plus AUC over all tokens.

This answers whether any Flux layer carries the information the gate needs, and whether the 6 candidate blocks used in run 101 were the wrong ones.

## Reading

| Finding | Reading |
|---|---|
| Flux's oracle gain is much smaller than SD 1.5's | Flux's errors are not false activations; the gate has little to remove. |
| Oracle gain is large but the gate AUC is low, and some scanned layer is clearly higher | Wrong layers: refit profiles there (a new pre-registered run). |
| Oracle gain is large, gate AUC is low, and no layer is higher | Flux's features do not carry the distinction at all. |
| Oracle gain is large and the gate AUC is fine | The way the gate is applied is wrong (seed-level, calibration). Test per-block gating and gain next. |
