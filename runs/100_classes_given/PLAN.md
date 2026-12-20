# Run 100: our pipeline in the scaling paper's setting (pre-registered 2026-12-20, before any run 100 map is scored)

## Why

The scaling paper (GoCA, CVPR 2026, `relevant literature/2603.06178v3.pdf`, code in `other repositories/goca`) reports that
newer backbones segment better once layers are weighted automatically and special tokens are rescaled:
VOC / Context / COCO-Object = SD 1.5 60.7 / 40.4 / 39.2, SDXL 65.6 / 42.3 / 44.3, Flux 70.7 / 51.1 / 48.1.

Its released code works in a different setting from ours:

- the classes present in each photo are read from the label map and put in the prompt (`captioner.py`, `existent_objects_gt`);
- each pixel takes the highest-scoring present class, with a background channel set by a threshold;
- mIoU is computed over a sweep of background thresholds and includes the background class.

Our usual protocol also queries only classes that are present, but scores each class's binary mask on its own
(class-macro mIoU over (photo, class) items with area ≥ 1%). The owner asked to run our pipeline in GoCA's setting,
on SD 1.5 and, if possible, Flux (not SD 3.5).

## Part A: SD 1.5 (no search, no new settings)

- **Method:** paper 2's adopted SD 1.5 settings (run 94 `new`, protocol 144), without the gate and with it (NEGATE).
  Nothing is tuned in this run.
- **Maps:** run 94's eval capture already holds every primary item (class area ≥ 1%). This run captures the remaining
  non-primary items of the same photos with the same code and settings (VOC 201, Context 3,277, COCO-Object 4,196 items),
  so every present class of every photo has a map. Shard 0 of each set first recomputes 3 run 94 items and prints the
  difference (check only; GPUs may differ slightly).
- **Combination:** per photo, each class map → bilinear to photo size, min-max, guided filter (as run 94 scoring);
  per pixel, the class with the highest value; background where that value is below the threshold.
- **Metric:** semantic mIoU over the dataset's classes plus background (VOC 21, Context 60 with label 0 as background,
  COCO-Object 81), intersections and unions summed over all photos of the set, void excluded (VOC 255, COCO crowd).
  Photo bootstrap (1,000) for intervals.
- **Photos:** VOC val 1,449; Context val 5,104; COCO val2017 photos with at least one annotated object (4,752 of 5,000).
- **Thresholds:** 0.55 (our fixed threshold) is the main number. The best threshold per set from {0.30 … 0.80} is also
  shown, labelled as using the labels, because GoCA's code reports a threshold sweep.

**Reported (descriptive, no pass/fail):** NEGATE and no-gate mIoU at 0.55 and at the best threshold; gate − no gate
(same capture); foreground-only mIoU; GoCA's published numbers alongside, marked as a different paper's photos and
protocol (so not a paired comparison).

## Part B: Flux (blocked until the Flux licence is accepted on Hugging Face)

FLUX.1-dev and FLUX.1-schnell are both gated; the account's token currently gets 403. Once access exists, the Flux part
(capture code, settings rule, primary test) will be added to this file and committed **before any Flux map is scored**.
The intended primary test is Flux − SD 1.5 in this same setting, same photos, no gate on either, so that the comparison
does not depend on refitting the gate.

## Not changed

BRACE untouched. Inference stays label-free beyond the class words, which this setting gives, as GoCA's does.
Held-out COCO-30 classes are not developed on (nothing is developed in part A).
