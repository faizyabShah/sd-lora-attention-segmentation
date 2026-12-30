# Run 127: pooled retest of runs 124–126 levers on 300 images (fixed before scoring, 2026-12-30)

## Images and capture

- **Images:** VOC train 100–400 of the seed-2026 shuffle (300 images).
- **Prior use of these images:**
  - 200–300 and 300–400 were the fresh sets of runs 124–126;
  - 100–200 was only used for run 123b (fusion), never for walk, background or noise decisions.
- **Capture:** one new capture for all arms, so every comparison is paired.
- **Setting:** true class list for both methods, gate on, single-word prompt, no guided filter.
- **Status:** this is a pooled re-estimate, not a clean confirmation; most of these images were seen before.

## Arms

| Arm | Walk | Noise draws |
|---|---|---|
| Rn0 | our R2 | 1 |
| Ravg4 | our R2 | mean of 4 |
| En0 | iSeg's entropy walk (8 iterations, 0.015) | 1 |
| Eavg4 | iSeg's entropy walk | mean of 4 |

**Decoders:**
- t55 (our usual);
- isg (iSeg's background rule);
- bgc (background as a class: 1 − max gate, walked with the same walk).

## Tests

Image bootstrap, 2,000 resamples, 95% CI. All three are reported as tests on the pooled 300.

1. **Walk swap:** En0 isg − Rn0 isg.
2. **Background class:** En0 bgc − En0 isg; also Rn0 bgc − Rn0 t55.
3. **Noise averaging:** Eavg4 isg − En0 isg; also Ravg4 t55 − Rn0 t55.

**Also reported:** best combination vs ours as now (Rn0 t55) and vs iSeg as released (true list, on 300–400 and 200–300 only, where it was run); Task 1; per-subset breakdown (100–200, 200–300, 300–400).
