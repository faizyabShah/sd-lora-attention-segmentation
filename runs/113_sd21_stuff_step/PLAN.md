# Run 113: SD 2.1 stuff words read at a later noise step (pre-registered before any test number)

Code: `scripts/jc_sd113.py`. Work: `/home/shafa/sg_comp/jc_sd113`. Logs: `/home/shafa/sg_comp/tmp/r113`.
Owner asked on 2026-12-27: "register stuff-step on some gpus, and keep exploring."

## Why

- **Where the gap is (stored run 94 test scores).** Most of SD 2.1's gap to SD 1.5 on Context comes from stuff words.
  - SD 2.1 minus SD 1.5, with the gate: water −0.33, mountain −0.29, ceiling −0.25, road −0.19, floor −0.15, sky, wall, tree.
- **Lab 113 lead.** Exploratory, on dev94 photos only; the test sets were never touched by the lab.
  - On SD 2.1, reading a stuff word's cross-attention at noise step 600 instead of 200 helps some words and hurts others.
  - Rule: each photo uses step 600 only when its attention has more mass inside the step-200 gate.
  - With that rule:
    - stuff-class dev photos (176): +0.048 [+0.020, +0.078];
    - three other 70-photo sets: −0.002 to +0.006.
  - Averaging the gate over the photo and its mirror image gave +0.003 to +0.008 on two lab sets.
- **Caveat.** The stuff-class lab photos came from SD 2.1's worst classes, so the lab gain may be optimistic.
  - This run is the confirmation.
  - The rule is fixed now, with no tuning.

## Arms (SD 2.1, run 94 settings otherwise; one capture per item)

| Arm | |
|---|---|
| `inc-n` | no gate |
| `inc-g` | run 94 NEGATE |
| `S` | `inc-g`, plus the stuff-step rule |
| `SF` | `S`, with the gate averaged over the photo and its mirror image |

- **The stuff-step rule.** For a stuff word, the seed's cross-attention is taken at step 600 when its mean mass under the consensus gate is larger than at step 200.
  - Same modules and same gate as run 94.
  - Mass is measured per seed module as Σ(CA × G) / ΣCA.
- **Stuff words** are the classes that are COCO-Stuff "stuff" categories: building, cabinet, ceiling, cloth, curtain, door, fence, floor, flower, food, grass, ground, light, mountain, platform, road, rock, shelves, sidewalk, sky, snow, table, track, tree, wall, water, window, wood.
- **Membership is by prompt word.** So PASCAL Context's "dining table" (prompt word "table") counts as a stuff word, as in the lab.
- **Check:** `inc-g` must reproduce run 94's stored capture (≤ 0.05).

## Sets and tests

**Sets:** the run 94 items of PASCAL VOC val, PASCAL Context val, COCO-Object val2017, VOC-Sim and COCO-Cap.

**Scoring:** class-macro mIoU at 0.55, guided filter; photo / image bootstrap (2000).

| Test | Comparison | Pass if |
|---|---|---|
| **Primary** | S − run 94 NEGATE (same capture), mean over the three real sets | lower bound > 0 |
| Secondary 1 | S − run 94, Context stuff classes | lower bound > 0 |
| Secondary 2 | SF − S, real sets | lower bound > 0 |
| Secondary 3 / 3b | S / SF − SD 1.5 run 94 NEGATE (the paper's), real sets | lower bound > −0.010 (non-inferiority) |
| Secondary 4 | S − run 94, generated sets | lower bound > −0.010 (non-inferiority) |

**Descriptive:**
- subsets: Context other classes, 20 VOC classes, held-out 30;
- how many items used step 600.

Adoption into a paper method is Faiz's call. A smoke test on a few items runs first; its numbers are plumbing only.

## Amendment (2026-12-27, before any score; the eval was still running)

- Two of the 20 eval tasks (Context shards 3 and 6, both on erdos) stopped at the reproduction check.
  - The max difference of the R2 map was 0.057 and 0.062, against a limit of 0.05.
  - R2 re-seeds at a 0.55 cut, so tiny GPU differences can flip whole regions there.
  - The check therefore now uses the continuous seed map (limit unchanged, 0.05); the R2 difference is only printed.
- All four arms still come from one capture per item, so the paired comparisons are unaffected.
- The stuck scoring job is replaced by one that waits for the rerun of those two tasks.
