# Run 56: second confirmation of run 54's D1 on the fresh conf2 photos (pre-registration)

Committed before conf2 is scored. Faiz asked for this test (2026-11-28). Paper 2's frozen method is not changed.

## 1. Question

Run 54's D1 is a walk with restart on the mean of the 3 decoder 64 × 64 self-attention layers (up_blocks.3.attentions.0/1/2
attn1), each at temperature 0.6, α 0.9, 60 steps, with our gated seed. It gained +0.026 on dev and +0.013
[−0.001, +0.024] on run 54's conf, missing the +0.02 bar. Does it hold on 80 fresh photos?

## 2. Set

conf2 (`jc_lab54/conf2`): 80 photos (27 VOC train, 27 Context train, 26 COCO train2017), 221 items (53 small). It was
built in run 55 and was never read; it is disjoint from run 54's dev and conf. Run 44's pass, words and profiles.

## 3. Decision (one candidate, so no Holm; same bars as run 54)

D1 is **confirmed** on conf2 vs `uL|V0` at 0.55 if all of the following hold:
1. Δ ≥ +0.02;
2. one-sided bootstrap p < 0.025 (2,000 paired photo resamples, class key (column, class), class-macro mIoU);
3. point Δ ≥ 0 in each of VOC, Context and COCO;
4. not-small Δ ≥ −0.005.

Script: `scripts/lab54_conf.py conf2 D1` (unchanged settings; it also prints D2, run 52's RWR and the no-gate maps as
descriptive rows).

Descriptive: D1 on run 54's conf and conf2 pooled (160 photos).

A confirmation would make D1 a candidate for run 44's benchmarks in a separate pre-registered run. Those benchmarks
would then be on their second use (run 53 was the first).
