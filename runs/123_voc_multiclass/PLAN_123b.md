# Run 123b: our maps × iSeg for standard multi-class segmentation (rule fixed on dev before scoring the confirmation set, 2026-12-30)

- **Dev:** the 100 VOC train images of run 123 (seed-2026 shuffle, first 100). All choices below were tuned there (in-sample).
- **Confirmation:** the next 100 images of the same shuffle (disjoint), scored once with the frozen rule.

## Frozen rule ("fused + vote2")

1. **Presence:** class c is kept if at least 2 of these 3 signals say so:
   - iSeg's TagCLIP image labels (as released);
   - our CLIP check (max of mean-fill crop and in-mask patch softmax over the 20 VOC names) ≥ 0.9;
   - our joint profile check (c wins the positive-profile competition on ≥ 50% of its own mask).
2. **iSeg maps:** iSeg run as released, but with its label set = TagCLIP ∪ CLIP ≥ 0.5 ∪ joint ≥ 0.5, so every candidate class has a map. Each class map (`fam`) is divided by its maximum.
3. **Fusion:** X_c = ours_c^0.3 × iSeg_c^0.7 over the kept classes. Pixel → argmax_c X_c if max ≥ 0.35, else background.

## Scoring and comparisons

- **Metric:** standard 21-class dataset mIoU (void excluded). Also the paper task (class given, present ≥ 1%, binary, class-macro) for reference.
- **Primary:** fused + vote2 − iSeg as released (TagCLIP labels). Image bootstrap, 2,000 resamples. Passes if the 95% CI is above 0.
- **Secondary:**
  - ours with our CLIP ≥ 0.7 AND joint ≥ 0.5 check (argmax at 0.55);
  - fused maps with TagCLIP presence (ours^0.3 × iSeg^0.7, threshold 0.35, iSeg maps from the TagCLIP run);
  - ceilings with the true class list: ours alone, iSeg alone, fused (ours^0.5 × iSeg^0.5, threshold 0.3; the dev best).
- **Dev results** (in-sample):

| Setting | mIoU |
|---|---:|
| iSeg released | 72.0 |
| ours + CLIP/joint check | 63.7 |
| fused + TagCLIP | 74.9 |
| **fused + vote2** | **77.3** |
| fused + true list | 81.9 |

Code: `code/xs.py`, `code/iseg100.py`, `code/voc_mc.py`, `code/voc_feats.py`, `code/voc_score.py`.
