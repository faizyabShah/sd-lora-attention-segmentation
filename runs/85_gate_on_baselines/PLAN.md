# Run 85: the gate inside DiffSegmenter, iSeg and NERVE, and NERVE's walk from our gated map (owner request, 2026-12-04)

JC's comment 3 asks us to isolate the gate: try it on top of other methods (DiffSegmenter, iSeg, NERVE), and run NERVE's walk from our gated map.

This is a **benchmark measurement of a plug-in**. Nothing is promoted into NEGATE. The design is fixed here before any score, and every arm is reported.

## Items

Run 44's primary real items (as run 82):

| Set | Photos | Items |
|---|---:|---:|
| VOC | 1,409 | 1,947 |
| Context | 5,104 | 22,691 |
| COCO-Object | 4,571 | 9,816 |

## The gate

- The gate is run 82's consensus gate G for each item: a 64 × 64 map in [0, 1], from one SD 1.5 pass with NEGATE's word and profiles.
  - It is computed from the queries of that pass. It never sees the other method's maps.
  - These are the same files as in run 82; nothing is recomputed.
- G is applied where each method's own propagation starts, so the propagation and the read-out stay as released.

## Arms

| Method | Ungated (as run 44) | Gated |
|---|---|---|
| DiffSegmenter | released class-word driver (run 44): per timestep, the weighted sum of min-maxed cross-attention maps, × the 64 × 64 self-attention; mean over timesteps; read-out bilinear, min-max, > 0.5 | the weighted cross-attention sum × G **before** the self-attention product, at every timestep. Same passes, same read-out. |
| iSeg | released settings, TagCLIP labels from run 44; label map | the queried class's column of iSeg's processed cross-attention (4096 × labels) × G **before** its entropy-reduced iterations; then the released normalisation, resize and `cam_to_label`. The same SD pass and the same processed cross-attention serve both read-outs. If TagCLIP did not list the class, the gate cannot act; the item is scored as released and counted. |
| NERVE | released config; seed 42 before each call; label map | `xG`: NERVE's CLIP map of the queried class × G (bilinear to its patch grid), then the released base score, refinement walk, final score and `cam_to_label`. `xGp`: the same, with the gated map rescaled so that its maximum equals the ungated map's maximum (peak-matched). |
| NERVE's walk from our map (NW) | — | NERVE's refinement (its SD 2.1 pass at t = 45, entropy-weighted fused self-attention, (1 − δ)(I − δF)⁻¹ then F) applied to NEGATE's min-maxed seeds from run 66's capture: gated (uL) and ungated (u-). |

### Why NERVE has two arms

Run 82 showed that a gated probability without rescaling loses the argmax to other classes. NERVE's final score also depends on the map's maximum.

- `xG` applies the gate exactly as in run 82.
- `xGp` removes the change of the maximum.

Both are reported. Neither is chosen after scoring.

DiffSegmenter and iSeg normalise each class map before their read-out, so a rescaled arm would be identical to the gated arm.

### Details of the NW arm

- **Input:** NERVE's entropy weighting is undefined for a single map (log of one class = 0), so its input is the two columns [s, 1 − s]. Column 0 is read out.
- **Read-out:** NEGATE's (min-max, 0.55, edge-aware filter; raw also reported).
- **Comparison:** NW is compared, item by item, with NEGATE's walk (R2 + filter) from the same seed in run 66 ("NERVE's walk − our walk").

## Reported (`runs/85_gate_on_baselines/result.md`)

- **For each method, arm and set:**
  - ungated and gated class-macro mIoU;
  - gated − ungated with a 95% paired photo bootstrap (2,000), labelled helps, hurts or not resolved.
- **Subsets:** Context and COCO, split into the 20 VOC classes and the other classes (descriptive).
- **NW:**
  - NERVE's walk vs our walk from the gated seed;
  - the gate's gain under each walk.
- **Checks:**
  - ungated mIoU vs run 44 on the same items;
  - the share of photos whose ungated label map is identical to run 44's;
  - iSeg's TagCLIP coverage of the queried class.

## Checks

- **Smoke:** 2 items (DiffSegmenter) or 2 photos (iSeg, NERVE) per set, scored and reported with tag `_smoke`.
- **Reproduction:** different GPUs can change label maps slightly, so the comparison with run 44 is descriptive.

## Compute (any GPU node)

| Method | Cost |
|---|---|
| DiffSegmenter | about 0.8 s per item |
| iSeg | about 0.4 s per photo |
| NERVE | about 1 s per photo plus four refinements per item |

About 30 GPU-hours in total, sharded, resumable.
