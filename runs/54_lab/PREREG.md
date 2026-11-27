# Run 54: iterative lab on 80 benchmark-domain photos, one confirmation on 80 fresh ones (pre-registration)

Committed before any capture. Driver: `scripts/jc_lab54.py`; lab helpers: `scripts/lab54_lib.py`. Cluster (SLURM),
authorised by Faiz for this lab. Paper 2's frozen method is not changed by this run.

## 1. Why

Run 52's walk with restart (RWR) was confirmed on 50 COCO train photos (+0.038), but run 53 showed that it does not
transfer to the real benchmarks: VOC −0.000, Context +0.002, COCO-Object +0.017. Small objects gained everywhere
(+0.017 to +0.029), but larger objects lost on VOC and Context (−0.009, −0.006). The run 52 dev set was COCO only,
and most of its items were small. This lab uses photos from the benchmarks' own domains, but never from their test splits.

## 2. Sets (photos disjoint from every test split, profile fit and earlier lab)

Each set has 80 photos: 27 PASCAL VOC 2012 train (segmentation list), 27 PASCAL Context train (59 classes; Context
images not in `context_val.txt`), and 26 COCO train2017. A photo qualifies if it has at least one primary item
(class area ≥ 1%). Every primary (photo, class) item is used.

- Order: a fixed shuffle (seed 54) of each pool. **dev** takes the first qualifying photos; **conf** takes the next ones.
- Exclusions (asserted):
  - run 44's VOC val, Context val and COCO-Object photos;
  - VOC train photos are not taken from Context's list, and vice versa (no photo twice);
  - COCO: run 42 / run 44 profile photos, fit40 photos, and the items of runs 50–52 whose lists are on the cluster
    (run 49's lists live on the VPU machine; it used a different shuffle of the same pool, so a small overlap is possible).
- Built (`items`): dev has 208 items (42 VOC / 109 Context / 57 COCO; 56 small); conf has 214 (40 / 124 / 50; 62 small).
- Pass, words and profiles: run 44's (`jc_ours44.keyword`, the MK4-LR gate at γ = 1, SD 1.5, t = 100, noise seed 0,
  "A photograph of a {word}"). The capture also stores `uL|V0` and `uL|RWR` from run 44 / 53 code as references, and checks the 77-token cross-attention against the recorder.
- Ground truth is used for scoring only.

## 3. The lab (dev, adaptive, in-sample)

The capture saves the raw attention once:
- cross-attention to all 77 tokens;
- the per-head target attention;
- the queries;
- the gates (MK4 and MK4-LR);
- the self-attention q/k at 16, 32 and 64, and every paired attn1 module.

Any read-out can then be tried on CPU or GPU without rerunning the model. Labs iterate on dev only: diagnose where V0
and RWR fail (per column, small vs large, wrong object vs extent), then try fixes for RWR and new label-free ideas.
Dev numbers are in-sample and are not evidence.

Scoring:
- class-macro mIoU at 0.55, where the class key is (column, class);
- 2,000-sample paired photo bootstrap;
- per-column numbers are reported as well.

## 4. Freeze and confirmation

Before conf is scored, at most 3 candidates are frozen in `runs/54_lab/FREEZE.md` (a commit), with all settings fixed.
Conf is scored once (`scripts/lab54_conf.py`).

A candidate is **confirmed** if all of the following hold on conf:
1. Δ vs `uL|V0` ≥ +0.02 overall, Holm over the candidates (one-sided bootstrap p, α = 0.025);
2. its point Δ ≥ 0 in each of the 3 columns;
3. its not-small Δ ≥ −0.005.

Rules 2 and 3 address run 53's failure. RWR (run 52's C2) is reported on conf as a descriptive reference.

A confirmed candidate goes to run 44's benchmarks in a separate pre-registered run. Those benchmarks were already
used by run 53, so that would be their second use; this will be stated.
