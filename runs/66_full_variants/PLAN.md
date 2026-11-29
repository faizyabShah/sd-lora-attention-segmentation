# Run 66: run 65's variants on all benchmarks (owner request, 2026-11-29)

This is an owner-requested descriptive run on the full benchmarks. Its variants and read-outs are fixed here before any score. Nothing is tuned on these sets.

## Benchmarks and their uses

| Benchmark | Items | Earlier use |
|---|---|---|
| VOC-Sim | 490 images | development set of the earlier pipeline |
| COCO-Cap | 707 images | runs 43 / 58 |
| PASCAL VOC val | 1,947 items | runs 44 / 57 |
| PASCAL Context val | 22,691 items | runs 44 / 57 |
| COCO-Object val | 9,816 items | runs 44 / 57 |

- **Real benchmarks:** this is their third use.
- **Generated benchmarks:** half H2 was scored before in runs 58 and 61 (D1, V0, the size switch); half H1 was the lab subset of runs 60–65.

## Fixed setup

**Pipeline:**
- **Real:** run 44's items, profiles and one pass, as in run 57.
- **Generated:** run 43's regeneration, split and half-split profiles H.
- **Seeds:** no gate, and the gated MK4-LR seed with γ 1.

**Maps, from one pass or regeneration per item:**
- **V0** (paper 2);
- **D1;**
- **R2**, re-seeding twice from max(seed, [r ≥ 0.55]).

**Read-outs:**
- raw, threshold 0.55;
- guided filter: gray image guide, radius 2% of the short side, eps 1e-3, then 0.55;
- DenseCRF (run 43/44's), on V0 and R2 only.

**Reported:** class-macro mIoU with a paired bootstrap. No pass/fail rule is attached; the results are read descriptively.

**Compute:** renyi only. Driver: `scripts/jc_d166.py`. Smoke: 3 real VOC items and 2 VOC-Sim images; its numbers are not used.
