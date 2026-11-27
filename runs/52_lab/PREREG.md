# Run 52: iterative lab on 50 development photos, one confirmation on 50 fresh photos (pre-registration)

**Status: exploratory.** The paper 2 method stays frozen. Inference is label-free; ground truth is for scoring only.
Driver: `scripts/jc_lab52.py` (capture), lab scripts under `runs/52_lab/`. Runs on the SLURM cluster (Faiz's
instruction of 2026-11-27); every compared map comes from the same capture.

## 1. Photos (fixed now; run 49's COCO train2017 development pool and permutation)

| Set | Pool positions | Photos | Items | Small (< 5%) | Classes |
|---|---|---:|---:|---:|---:|
| **dev** | 5000–5049 | 50 | 105 | 45 | 46 |
| **conf** | 6000–6049 | 50 | 89 | 30 | 39 |

No photo is shared with runs 49–51, the profile photos, or the fit photos (asserted by `items`).

## 2. Capture

SD 1.5, t = 100, noise seed 0, our pass code (runs 50–51). Prompts T ("A photograph of a {word}") and F (run 50's fixed
competitor list in iSeg's format). The capture saves raw attention (cross-attention to all tokens, queries, the MK4-LR
gate, self-attention queries and keys), so read-outs are computed from the saved tensors.

## 3. The lab (dev set only)

On the dev set I may try any label-free read-out, look at any score or map, and iterate freely. Dev results are
**in-sample and adaptive**: they are reported as such and never as evidence.

Constraints on every candidate:
- label-free at inference: it may use the target word, a fixed word list, and the image; never the photo's class list
  or any ground truth;
- read-out at our fixed threshold 0.55 after min-max (no per-set threshold tuning);
- SD 1.5 only, one pass per prompt (T and/or F), same capture.

## 4. Confirmation (conf set, used once)

- The conf set is captured but **not scored** until the candidates are frozen.
- **Freezing:** before scoring conf, I commit the candidate code and a list of at most **3** candidates.
- **References:** `T|UL|V0` (ours, frozen) and `F|UL|V0` (run 50's best lead).
- **Primary test, each candidate vs `T|UL|V0`:** class-macro mIoU at 0.55; 2,000-sample paired photo bootstrap.
  A candidate is **confirmed** if all of these hold:
  - Δ ≥ +0.02;
  - the lower end of the Holm-adjusted interval (number of candidates frozen) is > 0;
  - Δ on not-small items ≥ −0.01.
- **Secondary (descriptive):** Δ vs `F|UL|V0`, small / not small.
- A confirmed candidate still needs the run 44 test columns before any paper claim. A failed candidate is reported as
  failed and is not re-tuned on conf.
