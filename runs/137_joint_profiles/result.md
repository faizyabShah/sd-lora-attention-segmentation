# Run 137 (exploratory, owner idea): profiles of all classes learned together. FAILED on dev

**Gate:** one multinomial logistic classifier per gate module, trained on head features from the run 117 reference dumps.
- **Classes:** every word (top-5% rows of its positive photos) plus "none" (top-1% false activations of all words).
- **Gate for word w:** softmax probability of w.
- **Vocabularies:** the 20 VOC words (lrvoc) or all 113 profile words (lrall).
- **lrvocL:** softmax over the listed classes + none only.
- **base*lrvoc:** geometric mean with the current gate.

Dev VOC train 400–600, true list, iSeg walk, bgc:

| Arm | mIoU | chair | sheep | tv |
|---|---:|---:|---:|---:|
| current | 74.8 | 29.4 | 80.5 | 46.1 |
| base*lrvoc | 73.4 | 34.6 | 90.3 | 40.1 |
| lrvocL | 73.0 | 36.0 | 82.7 | 37.4 |
| lrvoc | 71.9 | 37.5 | 91.3 | 39.0 |
| lrall | 67.7 | 42.0 | 90.2 | 39.7 |

- **Joint training separates classes:** chair improves by up to 13 points and sheep by up to 11.
- **But it loses overall:** tv, sofa and table fall, and so does overall mIoU.
- **Descriptive:** with the isg decoder, lrall's Task 1 is 76.2 vs 74.5 (mIoU still lower).
