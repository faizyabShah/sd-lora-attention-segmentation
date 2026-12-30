# Run 125: more changes on top of "ours + iSeg walk" (exploratory; frozen on dev before scoring the fresh set, 2026-12-30)

- **Setting:** as run 124. True class list for both, gate kept, single-word prompt, 21-class mIoU, no guided filter.
- **Dev:** run 123's 100 VOC train images (in-sample).
- **Fresh set:** run 124's 100 images (200–300 of the shuffle). Already captured with these variants; not scored for any run 125 variant.

## Tried on dev

| Variant | What it changes | Best dev result |
|---|---|---|
| gate power 0.5 / 2 | seed gate strength | ≈ base |
| gate after the walk ×G, ×√G | gate placement | ≤ base |
| ungated walk then gate | gate placement | −4 |
| gate-weighted walk graph | walk stays inside the gated area | −10 |
| all-module gate consensus | gate source | −6 |
| class competition between gates | present classes' gates suppress each other | ≈ base |
| seed² | sharper seed | −10 |
| E4 | iSeg walk with 4 iterations | ≈ base |
| **mixR** | (iSeg walk + our R2) / 2 | **+2.8** with the background rule |
| **bgc decoder** (new) | background as a class: seed = 1 − max over present classes of the gate, walked with iSeg's walk; pixel → argmax over [background, classes] | **+1.8 to +3.7** |

| Dev result (21-class mIoU) | Background rule | bgc | bgc ×0.8 |
|---|---:|---:|---:|
| base | 75.5 | 77.3 | 79.3 |
| mixR | 78.3 | 79.1 | 80.4 |
| R2 | 74.7 | 78.4 | — |

## Frozen comparison on the fresh set

- **PRIMARY:** mixR + bgc (no tuned constant) − base with the background rule (run 124's winner), 21-class mIoU, image bootstrap (2,000 resamples). Passes if the 95% CI is above 0.
- **Secondary (descriptive):**
  - base + bgc − base with the background rule (background class alone);
  - mixR with the background rule − base with the background rule (walk mix alone);
  - mixR + bgc − our current method (R2, 0.55);
  - mixR + bgc ×0.8 (its 0.8 was tuned in-sample);
  - R2 + bgc;
  - Task 1 for all.
