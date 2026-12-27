# Run 114: paper 2 tables regenerated with the adopted method (descriptive; fixed before any full score)

Owner request (2026-12-28): "We need all of these new numbers and tables etc run and results put in the paper."

Code: `scripts/jc_d114.py`. Work: `/home/shafa/sg_comp/jc_d114`. Logs: `/home/shafa/sg_comp/tmp/r114`. GPUs: renyi (2).

## What this run is

On 2026-12-16 the owner adopted the run 94 settings as paper 2's method (protocol 144). Every table built with the old settings must be regenerated.

This run **measures** the method's components and design choices. It tunes nothing, promotes nothing, and has no pass/fail rule. Every row below is reported.

**The method** (run 94, SD 1.5):
- head-normalised MK4 gate, p5q1F fits;
- gate source: 8×8 (mid block) + up_blocks.1, consensus;
- seed t100, r8-16-64, γ 1, gain 4;
- walk τ 0.8, α 0.8, R2 re-seeding;
- guided filter, threshold 0.55.

`ours` must reproduce run 94's SD 1.5 capture; the seed is checked on the first items.

## Protocol on generated images

- Run 94, and so the adopted method, processes VOC-Sim and COCO-Cap images like photos:
  - one noised pass at t100;
  - real-photo profiles.
- The paper's earlier protocol read attention during generation, with profiles from the other half of each set.
- This run uses the run 94 protocol, so every setting is shared by every dataset. The paper text is updated to match.
- **Flagged for the owner.**

## Sets (all test sets; this is their reuse for a descriptive table)

| Set | Items |
|---|---|
| PASCAL VOC val | 1,947 |
| COCO val2017 | 9,816 (20 VOC / 60 other; held-out 30 reported) |
| VOC-Sim | 490 |
| COCO-Cap | 707 |
| PASCAL Context val | 22,691 (arms `n` and `ours` only, for Table 3's rows: method, DenseCRF read-out, two steps) |

- Context is not in the component or design tables, so it gets only the two arms.

## Arms (one capture per item; all arms of a column are paired)

| Arm | Seed gate |
|---|---|
| `n` | none |
| `ours` | the method |
| `each` | each seed module gated by its own gate, no consensus (64×64 modules have no gate and stay ungated) |
| `all` | consensus over all 11 low-res modules |
| `noF` | negatives without the F filter (run 93 head p5q1N fits) |
| `nohead` | raw concatenated features (run 93 raw p5q1F fits) |
| `none` | object profile only: cosine to the profile, min-max per module |
| `ctx` | context negatives |
| `K1` `K2` `K8` `K16` | false-activation centroids |
| `R5` `R100` | profiles from 5 / 100 reference photos; negatives unchanged |
| `tok-n` `tok` | generated sets only: OVAM's released token instead of the word (run 86's form, softmax over [<SoT>, token]), without / with the same gate |

**How the new arms are built:**
- **Context negatives:** from each of the word's own reference photos, the queries attended below the photo's median, a seeded 10% of each module's grid, clustered at K 4, no F filter.
- **`K1` to `K16`:** clusters of the same F-filtered false-activation pool as `ours`.
- **`R5`:** the five best-ranked of the 20 caption-matched COCO train photos.
- **`R100`:** run 42's 100 caption-matched photos (fewer where fewer exist; counts printed).
- R5 and R100 exist for the 80 COCO classes only, so Table 4 uses COCO.

**Propagations:**
- every arm: R2;
- `n`, `ours` and the token arms also: seed, D1 (walk without re-seeding), V0 (two self-attention steps).

**Read-outs** (run 66 scorer):
- raw and guided filter for V0 / R2;
- DenseCRF for `ours` (V0, R2).

## Reported (`result.md`)

- Class-macro mIoU at 0.55 for every row and column.
- Paired photo / image bootstrap differences (2000) from the method, and the gate gain.
- Sources for the paper's tables:
  - components (Table 5);
  - gate design (Table 6);
  - reference photos (Table 4);
  - OVAM token rows (Table 2);
  - per-class tables and threshold curves (supplementary), from the stored scores.
