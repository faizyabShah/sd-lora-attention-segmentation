# Run 117 SD 1.5 development screen (registered in PLAN.md, commit e5a131326)

4550 development items (dev94 1460 + lab116c 3090), one capture per item, both arms from the same pass; class-macro mIoU at
0.55, guided filter; 95% image bootstrap (1000).

| group | items | old profiles | new profiles | new − old [95%] |
|---|---:|---:|---:|---|
| VOC (train) | 1917 | 75.6 | 76.0 | +0.4 [−0.1, +0.9] |
| Context (train) | 1626 | 48.0 | 48.9 | +0.9 [−0.1, +1.7] |
| COCO train, VOC classes | 466 | 65.2 | 65.1 | −0.1 [−0.9, +0.7] |
| COCO train, 30 dev classes | 541 | 51.1 | 52.7 | +1.5 [−0.1, +3.5] |

**Primary: mean of the four groups +0.68 [+0.16, +1.24], worst group −0.1 → PASSED.**

By item set: dev94 −0.7 / +0.0 / −0.3 / +3.2; lab116c +0.6 / +0.9 / +0.5 / +0.5.
Per word (COCO, ≥ 10 items), largest changes: cell phone +6.6, orange +6.4, refrigerator +5.0, car +4.9, spoon +3.8 …
handbag −5.6, boat −4.4, bench −4.1, zebra −3.7, cat −3.1 (words whose photos changed only by re-sampling vary both ways).

Next (per PLAN.md): a registered full SD 1.5 run on all benchmarks with the new profiles, then SD 2.1 and SDXL.
