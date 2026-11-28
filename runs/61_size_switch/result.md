# Run 61 result: size-switched walk temperature S — CONFIRMED

Pre-registration `PREREG.md` (acc9a238f). Both tests passed; details in `result_conf3.md` and `result_generated.md`.

## Tests

| Test | Set | S − D1 [95%] | Rule | Verdict |
|---|---|---|---|---|
| R (real non-inferiority) | conf3, 80 fresh photos, 201 items | +0.004 [−0.002, +0.010]; one-sided lower bound −0.001 | lower bound > −0.010 | **PASS** |
| G (generated gain) | VOC-Sim H2, 237 images | +0.021 [+0.014, +0.029], p < 0.001 | one-sided p < 0.025 | **PASS** |
| G | COCO-Cap H2, 351 images | +0.010 [−0.001, +0.021] | point Δ ≥ 0 | **PASS** |

## Descriptive

- **S vs V0:**
  - generated VOC-Sim −0.002 [−0.009, +0.004] (level);
  - COCO-Cap +0.005 [−0.010, +0.019] (level);
  - conf3 +0.014 [−0.000, +0.025].
  - So S closes D1's generated-image gap to V0 and keeps D1's real-photo advantage.
- **How often the switch fires:** conf3 44% of items; VOC-Sim 74%; COCO-Cap 46%.
- **Temperature 1.0 alone:**
  - conf3 −0.010 (small items −0.066);
  - VOC-Sim +0.029, COCO-Cap +0.013 vs D1.
  - The switch keeps most of this generated-image gain without the real-photo loss.
- **Word not in prompt (COCO-Cap):** S − D1 +0.001, S − V0 −0.009 [−0.024, +0.001] (not resolved).
- **Regeneration:** D1 here vs run 58's saved maps differs by median 8e-4, with a few images up to 0.29. Those are probably GPU differences, and all compared maps here share one capture.

## What follows

- S is a candidate the owner may adopt for paper 2. Paper 2's method is still V0 (section 141).
- On the real benchmarks only D1 has been scored (run 57). S there would be their third use and needs its own pre-registered run.
- conf3 is now used.
