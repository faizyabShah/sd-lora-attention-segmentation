# Run 111: where SD 2.1's gate is weak (diagnostic, dev94; `PLAN.md`)

Oracle parts use ground truth (diagnostic only). Class-macro mIoU at 0.55, guided filter, mean of the dev columns; pixel AUC in-mask (> 50 %) vs out-of-mask (< 10 %) tokens, mean over items.

## Dev mIoU by gate variant

| Gate | sd21 (5) | sd15 (5) | sd21 − method [95%] | sd15 − method [95%] |
|---|---:|---:|---:|---:|
| no gate | 0.6051 | 0.4379 | +0.0013 [+0.0012, +0.0015] | -0.2092 [-0.2444, -0.1739] |
| profile gate (method) | 0.6037 | 0.6470 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| oracle positive + profile negatives | 0.6130 | 0.6975 | +0.0092 [+0.0037, +0.0147] | +0.0505 [+0.0354, +0.0656] |
| profile positive + oracle negatives | 0.5372 | 0.5847 | -0.0665 [-0.1331, +0.0001] | -0.0623 [-0.1209, -0.0036] |
| oracle positive + oracle negatives | 0.6242 | 0.6866 | +0.0204 [+0.0184, +0.0225] | +0.0396 [+0.0256, +0.0536] |
| perfect gate (mask) | 0.8119 | 0.7394 | +0.2082 [+0.1808, +0.2355] | +0.0923 [+0.0891, +0.0956] |

Share of the perfect-gate headroom (variant − no gate) / (perfect − no gate):

| Gate | sd21 | sd15 |
|---|---:|---:|
| profile gate (method) | -0.01 | 0.69 |
| oracle positive + profile negatives | 0.04 | 0.86 |
| profile positive + oracle negatives | -0.33 | 0.49 |
| oracle positive + oracle negatives | 0.09 | 0.83 |

By dev column:

| Gate | sd21 voc | sd21 context | sd21 coco60d | sd15 voc | sd15 context | sd15 coco60d |
|---|---:|---:|---:|---:|---:|---:|
| no gate | 0.903 | 0.912 | 0.000 | 0.941 | 0.289 | 0.084 |
| profile gate (method) | 0.899 | 0.912 | 0.000 | 0.958 | 0.849 | 0.134 |
| oracle positive + profile negatives | 0.888 | 0.912 | 0.038 | 0.917 | 0.839 | 0.337 |
| profile positive + oracle negatives | 0.900 | 0.711 | 0.000 | 0.955 | 0.539 | 0.260 |
| oracle positive + oracle negatives | 0.894 | 0.894 | 0.085 | 0.952 | 0.793 | 0.315 |
| perfect gate (mask) | 0.810 | 0.921 | 0.705 | 0.871 | 0.902 | 0.445 |

## Consensus gate AUC (64 x 64, the incumbent's modules)

| Gate | sd21 all | sd21 active | sd15 all | sd15 active |
|---|---:|---:|---:|---:|
| profile gate (method) | 0.971 | 0.882 | 0.982 | 0.922 |
| oracle positive + profile negatives | 0.991 | 0.962 | 0.992 | 0.976 |
| profile positive + oracle negatives | 0.875 | 0.925 | 0.947 | 0.955 |
| oracle positive + oracle negatives | 0.982 | 0.970 | 0.979 | 0.981 |

## Per-module AUC, sd21 (method gate / oracle-part gate; all tokens, active tokens)

| Module | side | method all | method active | oracle all | oracle active |
|---|---:|---:|---:|---:|---:|
| `mid_block.attentions.0.transformer_blocks.0.attn2` | 8 | 0.368 | 0.376 | 0.857 | 0.944 |
| `down_blocks.2.attentions.0.transformer_blocks.0.attn2` | 16 | 0.911 | 0.834 | 0.955 | 0.912 |
| `down_blocks.2.attentions.1.transformer_blocks.0.attn2` | 16 | 0.974 | 0.922 | 0.978 | 0.882 |
| `up_blocks.1.attentions.0.transformer_blocks.0.attn2` | 16 | 0.951 | 0.861 | 0.994 | 0.994 |
| `up_blocks.1.attentions.1.transformer_blocks.0.attn2` | 16 | 0.969 | 0.938 | 0.917 | 0.894 |
| `up_blocks.1.attentions.2.transformer_blocks.0.attn2` | 16 | 0.964 | 0.950 | 0.984 | 1.000 |
| `down_blocks.1.attentions.0.transformer_blocks.0.attn2` | 32 | 0.677 | 0.623 | 0.820 | 0.943 |
| `down_blocks.1.attentions.1.transformer_blocks.0.attn2` | 32 | 0.802 | 0.712 | 0.917 | 0.976 |
| `up_blocks.2.attentions.0.transformer_blocks.0.attn2` | 32 | 0.717 | 0.716 | 0.986 | 0.995 |
| `up_blocks.2.attentions.1.transformer_blocks.0.attn2` | 32 | 0.927 | 0.809 | 0.964 | 0.967 |
| `up_blocks.2.attentions.2.transformer_blocks.0.attn2` | 32 | 0.708 | 0.801 | 0.986 | 0.982 |

## Per-module AUC, sd15 (method gate / oracle-part gate; all tokens, active tokens)

| Module | side | method all | method active | oracle all | oracle active |
|---|---:|---:|---:|---:|---:|
| `mid_block.attentions.0.transformer_blocks.0.attn2` | 8 | 0.991 | 1.000 | 1.000 | 1.000 |
| `down_blocks.2.attentions.0.transformer_blocks.0.attn2` | 16 | 0.785 | 0.792 | 0.961 | 0.968 |
| `down_blocks.2.attentions.1.transformer_blocks.0.attn2` | 16 | 0.971 | 0.951 | 0.978 | 0.998 |
| `up_blocks.1.attentions.0.transformer_blocks.0.attn2` | 16 | 0.969 | 0.882 | 0.937 | 0.973 |
| `up_blocks.1.attentions.1.transformer_blocks.0.attn2` | 16 | 0.968 | 0.923 | 0.945 | 0.984 |
| `up_blocks.1.attentions.2.transformer_blocks.0.attn2` | 16 | 0.943 | 0.954 | 0.988 | 0.991 |
| `down_blocks.1.attentions.0.transformer_blocks.0.attn2` | 32 | 0.795 | 0.625 | 0.859 | 0.964 |
| `down_blocks.1.attentions.1.transformer_blocks.0.attn2` | 32 | 0.615 | 0.530 | 0.951 | 0.977 |
| `up_blocks.2.attentions.0.transformer_blocks.0.attn2` | 32 | 0.681 | 0.600 | 0.989 | 0.988 |
| `up_blocks.2.attentions.1.transformer_blocks.0.attn2` | 32 | 0.869 | 0.852 | 0.987 | 0.980 |
| `up_blocks.2.attentions.2.transformer_blocks.0.attn2` | 32 | 0.713 | 0.607 | 0.932 | 0.994 |
