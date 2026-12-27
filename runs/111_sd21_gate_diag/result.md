# Run 111: where SD 2.1's gate is weak (diagnostic, dev94; `PLAN.md`)

Oracle parts use ground truth (diagnostic only). Class-macro mIoU at 0.55, guided filter, mean of the dev columns; pixel AUC in-mask (> 50 %) vs out-of-mask (< 10 %) tokens, mean over items.

## Dev mIoU by gate variant

| Gate | sd21 (1460) | sd15 (1460) | sd21 − method [95%] | sd15 − method [95%] |
|---|---:|---:|---:|---:|
| no gate | 0.5426 | 0.5257 | -0.0709 [-0.0805, -0.0512] | -0.0811 [-0.0958, -0.0674] |
| profile gate (method) | 0.6135 | 0.6068 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| oracle positive + profile negatives | 0.7029 | 0.7409 | +0.0894 [+0.0772, +0.1036] | +0.1341 [+0.1141, +0.1457] |
| profile positive + oracle negatives | 0.6589 | 0.6394 | +0.0454 [+0.0331, +0.0590] | +0.0326 [+0.0148, +0.0440] |
| oracle positive + oracle negatives | 0.7274 | 0.7571 | +0.1140 [+0.1002, +0.1305] | +0.1503 [+0.1280, +0.1636] |
| perfect gate (mask) | 0.7781 | 0.8290 | +0.1647 [+0.1475, +0.1806] | +0.2222 [+0.1986, +0.2323] |

Share of the perfect-gate headroom (variant − no gate) / (perfect − no gate):

| Gate | sd21 | sd15 |
|---|---:|---:|
| profile gate (method) | 0.30 | 0.27 |
| oracle positive + profile negatives | 0.68 | 0.71 |
| profile positive + oracle negatives | 0.49 | 0.37 |
| oracle positive + oracle negatives | 0.78 | 0.76 |

By dev column:

| Gate | sd21 voc | sd21 coco | sd21 context | sd21 coco60d | sd15 voc | sd15 coco | sd15 context | sd15 coco60d |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no gate | 0.682 | 0.556 | 0.391 | 0.541 | 0.665 | 0.539 | 0.392 | 0.506 |
| profile gate (method) | 0.741 | 0.652 | 0.496 | 0.565 | 0.743 | 0.657 | 0.509 | 0.517 |
| oracle positive + profile negatives | 0.802 | 0.717 | 0.646 | 0.646 | 0.851 | 0.749 | 0.701 | 0.662 |
| profile positive + oracle negatives | 0.746 | 0.683 | 0.584 | 0.623 | 0.758 | 0.655 | 0.579 | 0.566 |
| oracle positive + oracle negatives | 0.816 | 0.719 | 0.683 | 0.691 | 0.855 | 0.748 | 0.736 | 0.690 |
| perfect gate (mask) | 0.830 | 0.754 | 0.778 | 0.750 | 0.890 | 0.811 | 0.830 | 0.786 |

## Consensus gate AUC (64 x 64, the incumbent's modules)

| Gate | sd21 all | sd21 active | sd15 all | sd15 active |
|---|---:|---:|---:|---:|
| profile gate (method) | 0.907 | 0.854 | 0.922 | 0.872 |
| oracle positive + profile negatives | 0.983 | 0.958 | 0.986 | 0.966 |
| profile positive + oracle negatives | 0.860 | 0.916 | 0.897 | 0.925 |
| oracle positive + oracle negatives | 0.975 | 0.965 | 0.984 | 0.973 |

## Per-module AUC, sd21 (method gate / oracle-part gate; all tokens, active tokens)

| Module | side | method all | method active | oracle all | oracle active |
|---|---:|---:|---:|---:|---:|
| `mid_block.attentions.0.transformer_blocks.0.attn2` | 8 | 0.482 | 0.490 | 0.844 | 0.892 |
| `down_blocks.2.attentions.0.transformer_blocks.0.attn2` | 16 | 0.793 | 0.760 | 0.973 | 0.989 |
| `down_blocks.2.attentions.1.transformer_blocks.0.attn2` | 16 | 0.882 | 0.856 | 0.975 | 0.987 |
| `up_blocks.1.attentions.0.transformer_blocks.0.attn2` | 16 | 0.837 | 0.816 | 0.981 | 0.988 |
| `up_blocks.1.attentions.1.transformer_blocks.0.attn2` | 16 | 0.897 | 0.868 | 0.972 | 0.985 |
| `up_blocks.1.attentions.2.transformer_blocks.0.attn2` | 16 | 0.887 | 0.854 | 0.974 | 0.984 |
| `down_blocks.1.attentions.0.transformer_blocks.0.attn2` | 32 | 0.675 | 0.654 | 0.954 | 0.978 |
| `down_blocks.1.attentions.1.transformer_blocks.0.attn2` | 32 | 0.676 | 0.679 | 0.948 | 0.974 |
| `up_blocks.2.attentions.0.transformer_blocks.0.attn2` | 32 | 0.707 | 0.727 | 0.971 | 0.983 |
| `up_blocks.2.attentions.1.transformer_blocks.0.attn2` | 32 | 0.766 | 0.751 | 0.967 | 0.985 |
| `up_blocks.2.attentions.2.transformer_blocks.0.attn2` | 32 | 0.677 | 0.688 | 0.979 | 0.987 |

## Per-module AUC, sd15 (method gate / oracle-part gate; all tokens, active tokens)

| Module | side | method all | method active | oracle all | oracle active |
|---|---:|---:|---:|---:|---:|
| `mid_block.attentions.0.transformer_blocks.0.attn2` | 8 | 0.888 | 0.868 | 0.981 | 0.994 |
| `down_blocks.2.attentions.0.transformer_blocks.0.attn2` | 16 | 0.700 | 0.687 | 0.979 | 0.991 |
| `down_blocks.2.attentions.1.transformer_blocks.0.attn2` | 16 | 0.798 | 0.767 | 0.980 | 0.991 |
| `up_blocks.1.attentions.0.transformer_blocks.0.attn2` | 16 | 0.896 | 0.872 | 0.985 | 0.992 |
| `up_blocks.1.attentions.1.transformer_blocks.0.attn2` | 16 | 0.894 | 0.860 | 0.978 | 0.987 |
| `up_blocks.1.attentions.2.transformer_blocks.0.attn2` | 16 | 0.807 | 0.797 | 0.986 | 0.992 |
| `down_blocks.1.attentions.0.transformer_blocks.0.attn2` | 32 | 0.641 | 0.642 | 0.954 | 0.979 |
| `down_blocks.1.attentions.1.transformer_blocks.0.attn2` | 32 | 0.569 | 0.561 | 0.972 | 0.978 |
| `up_blocks.2.attentions.0.transformer_blocks.0.attn2` | 32 | 0.676 | 0.657 | 0.980 | 0.987 |
| `up_blocks.2.attentions.1.transformer_blocks.0.attn2` | 32 | 0.743 | 0.751 | 0.972 | 0.986 |
| `up_blocks.2.attentions.2.transformer_blocks.0.attn2` | 32 | 0.644 | 0.648 | 0.973 | 0.986 |

## Reading (written after the report; readings 1–3 as fixed in PLAN.md)

1. **Features vs profiles: the features are fine and the profiles are the weak part.** With oracle positives and negatives, consensus AUC on active tokens is SD 2.1 0.965 vs SD 1.5 0.973. That difference is −0.008, within the 0.02 bar.
2. **Positives vs negatives: the positives are the bottleneck, on both backbones.**
   - SD 2.1: oracle positive +0.089 vs oracle negatives +0.045.
   - SD 1.5: +0.134 vs +0.033.
   - The reference-photo positive mean does not match the object in the photo at hand.
3. **Modules: no better layers.** No SD 2.1 module outside `up_blocks.1` beats its oracle AUC (0.984–0.988) by more than 0.02. down_blocks.2 is 0.987–0.989. The 8 × 8 method gate is at chance (0.49), as run 94 found.
4. **Descriptive, not pre-registered; the most important number here.**
   - Even a *perfect* gate leaves SD 2.1 below SD 1.5 on dev: 0.778 vs 0.829. With oracle positives and negatives it is 0.727 vs 0.757.
   - So once the gate removes false activations, SD 2.1's map *inside the object* is weaker than SD 1.5's. Its ungated lead comes from fewer false activations, and a gate cancels that lead.
   - This fits the large-object deficit on test, and it limits what any gate change can recover.
   - On dev, the method gate reaches the same share of headroom on both backbones: 0.30 vs 0.27.
   - Dev94 itself does not show the test gap (method SD 2.1 0.6135 vs SD 1.5 0.6068).
5. **Next levers:**
   - a label-free photo-specific positive for the gate (targets reading 2; likely helps SD 1.5 as well);
   - for SD 2.1 to catch up specifically, better in-object coverage of the seed (reading 4).
