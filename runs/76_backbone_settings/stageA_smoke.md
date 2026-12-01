# Run 76 stage A: ungated seed and graph on dev76 (`PLAN.md`)

Class-macro mIoU at 0.55 on the 64 x 64 map (no filter, no gate). Score = mean of the VOC and COCO columns. Rule A: best score; run 75's configuration kept if within 0.010; ties to smaller t, input, module count.


## sd15 (2 items: 2 VOC, 0 COCO; 60 candidates)

Run 75 configuration: score nan (rank 10). Best: nan. SD 1.5 is a control (not selected).

| # | t / input | seed modules | graph | VOC | COCO | score | seed only VOC / COCO |
|---|---|---|---|---:|---:|---:|---|
| 1 | t100_px512 | r16-32-64 | up3 | 0.918 | nan | nan | 0.680 / nan |
| 2 | t100_px512 | r16-32 | up3 | 0.937 | nan | nan | 0.636 / nan |
| 3 | t100_px512 | r16-64 | up3 | 0.929 | nan | nan | 0.641 / nan |
| 4 | t100_px512 | r16 | up3 | 0.940 | nan | nan | 0.618 / nan |
| 5 | t100_px512 | r32-64 | up3 | 0.900 | nan | nan | 0.388 / nan |
| 6 | t100_px512 | r32 | up3 | 0.460 | nan | nan | 0.262 / nan |
| 7 | t100_px512 | r64 | up3 | 0.463 | nan | nan | 0.068 / nan |
| 8 | t100_px512 | r8-16-32-64 | up3 | 0.917 | nan | nan | 0.680 / nan |
| 9 | t100_px512 | r8-16-32 | up3 | 0.937 | nan | nan | 0.649 / nan |
| 10 | t100_px512 | r8-16-64 | up3 | 0.931 | nan | nan | 0.605 / nan | ← run 75
| 11 | t100_px512 | r8-16 | up3 | 0.941 | nan | nan | 0.603 / nan |
| 12 | t100_px512 | r8-32-64 | up3 | 0.899 | nan | nan | 0.667 / nan |

Best candidate per t / input:

| t / input | best seed modules · graph | score |
|---|---|---:|
| t100_px512 | r16-32-64 · up3 | nan |
| t200_px512 | r16-32-64 · up3 | nan |
| t400_px512 | r16-32-64 · up3 | nan |
| t50_px512 | r16-32-64 · up3 | nan |

Single cross-attention modules, seed only, t100_px512:

| module | VOC | COCO | mean |
|---|---:|---:|---:|
| `down_blocks.0.a0.b0` | 0.060 | nan | nan |
| `down_blocks.0.a1.b0` | 0.000 | nan | nan |
| `down_blocks.1.a0.b0` | 0.189 | nan | nan |
| `down_blocks.1.a1.b0` | 0.005 | nan | nan |
| `down_blocks.2.a0.b0` | 0.253 | nan | nan |
| `down_blocks.2.a1.b0` | 0.347 | nan | nan |
| `mid_block.a0.b0` | 0.317 | nan | nan |
| `up_blocks.1.a0.b0` | 0.607 | nan | nan |
| `up_blocks.1.a1.b0` | 0.578 | nan | nan |
| `up_blocks.1.a2.b0` | 0.136 | nan | nan |
| `up_blocks.2.a0.b0` | 0.058 | nan | nan |
| `up_blocks.2.a1.b0` | 0.249 | nan | nan |
| `up_blocks.2.a2.b0` | 0.230 | nan | nan |
| `up_blocks.3.a0.b0` | 0.016 | nan | nan |
| `up_blocks.3.a1.b0` | 0.000 | nan | nan |
| `up_blocks.3.a2.b0` | 0.034 | nan | nan |

## sd21 (2 items: 2 VOC, 0 COCO; 60 candidates)

Run 75 configuration: score nan (rank 10). Best: nan. **Chosen (rule A): t100_px512 · r16-32-64 · graph up3**

| # | t / input | seed modules | graph | VOC | COCO | score | seed only VOC / COCO |
|---|---|---|---|---:|---:|---:|---|
| 1 | t100_px512 | r16-32-64 | up3 | 0.995 | nan | nan | 0.742 / nan |
| 2 | t100_px512 | r16-32 | up3 | 0.806 | nan | nan | 0.686 / nan |
| 3 | t100_px512 | r16-64 | up3 | 0.992 | nan | nan | 0.478 / nan |
| 4 | t100_px512 | r16 | up3 | 0.977 | nan | nan | 0.616 / nan |
| 5 | t100_px512 | r32-64 | up3 | 0.995 | nan | nan | 0.635 / nan |
| 6 | t100_px512 | r32 | up3 | 0.765 | nan | nan | 0.522 / nan |
| 7 | t100_px512 | r64 | up3 | 0.345 | nan | nan | 0.044 / nan |
| 8 | t100_px512 | r8-16-32-64 | up3 | 0.994 | nan | nan | 0.742 / nan |
| 9 | t100_px512 | r8-16-32 | up3 | 0.956 | nan | nan | 0.688 / nan |
| 10 | t100_px512 | r8-16-64 | up3 | 0.992 | nan | nan | 0.486 / nan | ← run 75
| 11 | t100_px512 | r8-16 | up3 | 0.977 | nan | nan | 0.614 / nan |
| 12 | t100_px512 | r8-32-64 | up3 | 0.995 | nan | nan | 0.643 / nan |

Best candidate per t / input:

| t / input | best seed modules · graph | score |
|---|---|---:|
| t100_px512 | r16-32-64 · up3 | nan |
| t200_px512 | r16-32-64 · up3 | nan |
| t400_px512 | r16-32-64 · up3 | nan |
| t50_px512 | r16-32-64 · up3 | nan |

Single cross-attention modules, seed only, t100_px512:

| module | VOC | COCO | mean |
|---|---:|---:|---:|
| `down_blocks.0.a0.b0` | 0.015 | nan | nan |
| `down_blocks.0.a1.b0` | 0.012 | nan | nan |
| `down_blocks.1.a0.b0` | 0.328 | nan | nan |
| `down_blocks.1.a1.b0` | 0.231 | nan | nan |
| `down_blocks.2.a0.b0` | 0.467 | nan | nan |
| `down_blocks.2.a1.b0` | 0.534 | nan | nan |
| `mid_block.a0.b0` | 0.018 | nan | nan |
| `up_blocks.1.a0.b0` | 0.606 | nan | nan |
| `up_blocks.1.a1.b0` | 0.603 | nan | nan |
| `up_blocks.1.a2.b0` | 0.595 | nan | nan |
| `up_blocks.2.a0.b0` | 0.137 | nan | nan |
| `up_blocks.2.a1.b0` | 0.237 | nan | nan |
| `up_blocks.2.a2.b0` | 0.332 | nan | nan |
| `up_blocks.3.a0.b0` | 0.043 | nan | nan |
| `up_blocks.3.a1.b0` | 0.001 | nan | nan |
| `up_blocks.3.a2.b0` | 0.032 | nan | nan |

## sdxl (2 items: 2 VOC, 0 COCO; 144 candidates)

Run 75 configuration: score nan (rank 8). Best: nan. **Chosen (rule A): t100_px1024 · high|all · graph all**

| # | t / input | seed modules | graph | VOC | COCO | score | seed only VOC / COCO |
|---|---|---|---|---:|---:|---:|---|
| 1 | t100_px1024 | high|all | all | 0.016 | nan | nan | 0.031 / nan |
| 2 | t100_px1024 | high|all | first | 0.017 | nan | nan | 0.031 / nan |
| 3 | t100_px1024 | high|first | all | 0.016 | nan | nan | 0.052 / nan |
| 4 | t100_px1024 | high|first | first | 0.017 | nan | nan | 0.052 / nan |
| 5 | t100_px1024 | low-high|all | all | 0.985 | nan | nan | 0.767 / nan |
| 6 | t100_px1024 | low-high|all | first | 0.985 | nan | nan | 0.767 / nan |
| 7 | t100_px1024 | low-high|first | all | 0.527 | nan | nan | 0.525 / nan |
| 8 | t100_px1024 | low-high|first | first | 0.519 | nan | nan | 0.525 / nan | ← run 75
| 9 | t100_px1024 | low|all | all | 0.986 | nan | nan | 0.782 / nan |
| 10 | t100_px1024 | low|all | first | 0.986 | nan | nan | 0.782 / nan |
| 11 | t100_px1024 | low|first | all | 0.979 | nan | nan | 0.768 / nan |
| 12 | t100_px1024 | low|first | first | 0.981 | nan | nan | 0.768 / nan |

Best candidate per t / input:

| t / input | best seed modules · graph | score |
|---|---|---:|
| t100_px1024 | high|all · all | nan |
| t100_px512 | high|all · all | nan |
| t100_px768 | high|all · all | nan |
| t200_px1024 | high|all · all | nan |
| t200_px512 | high|all · all | nan |
| t200_px768 | high|all · all | nan |
| t400_px1024 | high|all · all | nan |
| t400_px512 | high|all · all | nan |
| t400_px768 | high|all · all | nan |
| t50_px1024 | high|all · all | nan |
| t50_px512 | high|all · all | nan |
| t50_px768 | high|all · all | nan |

Single cross-attention modules, seed only, t100_px1024:

| module | VOC | COCO | mean |
|---|---:|---:|---:|
| `down_blocks.1.a0.b0` | 0.033 | nan | nan |
| `down_blocks.1.a0.b1` | 0.007 | nan | nan |
| `down_blocks.1.a1.b0` | 0.004 | nan | nan |
| `down_blocks.1.a1.b1` | 0.011 | nan | nan |
| `down_blocks.2.a0.b0` | 0.043 | nan | nan |
| `down_blocks.2.a0.b1` | 0.088 | nan | nan |
| `down_blocks.2.a0.b2` | 0.200 | nan | nan |
| `down_blocks.2.a0.b3` | 0.094 | nan | nan |
| `down_blocks.2.a0.b4` | 0.099 | nan | nan |
| `down_blocks.2.a0.b5` | 0.029 | nan | nan |
| `down_blocks.2.a0.b6` | 0.020 | nan | nan |
| `down_blocks.2.a0.b7` | 0.013 | nan | nan |
| `down_blocks.2.a0.b8` | 0.016 | nan | nan |
| `down_blocks.2.a0.b9` | 0.079 | nan | nan |
| `down_blocks.2.a1.b0` | 0.029 | nan | nan |
| `down_blocks.2.a1.b1` | 0.119 | nan | nan |
| `down_blocks.2.a1.b2` | 0.272 | nan | nan |
| `down_blocks.2.a1.b3` | 0.597 | nan | nan |
| `down_blocks.2.a1.b4` | 0.622 | nan | nan |
| `down_blocks.2.a1.b5` | 0.210 | nan | nan |
| `down_blocks.2.a1.b6` | 0.036 | nan | nan |
| `down_blocks.2.a1.b7` | 0.023 | nan | nan |
| `down_blocks.2.a1.b8` | 0.411 | nan | nan |
| `down_blocks.2.a1.b9` | 0.248 | nan | nan |
| `mid_block.a0.b0` | 0.403 | nan | nan |
| `mid_block.a0.b1` | 0.475 | nan | nan |
| `mid_block.a0.b2` | 0.556 | nan | nan |
| `mid_block.a0.b3` | 0.458 | nan | nan |
| `mid_block.a0.b4` | 0.019 | nan | nan |
| `mid_block.a0.b5` | 0.028 | nan | nan |
| `mid_block.a0.b6` | 0.034 | nan | nan |
| `mid_block.a0.b7` | 0.007 | nan | nan |
| `mid_block.a0.b8` | 0.042 | nan | nan |
| `mid_block.a0.b9` | 0.018 | nan | nan |
| `up_blocks.0.a0.b0` | 0.644 | nan | nan |
| `up_blocks.0.a0.b1` | 0.622 | nan | nan |
| `up_blocks.0.a0.b2` | 0.576 | nan | nan |
| `up_blocks.0.a0.b3` | 0.531 | nan | nan |
| `up_blocks.0.a0.b4` | 0.441 | nan | nan |
| `up_blocks.0.a0.b5` | 0.522 | nan | nan |
| `up_blocks.0.a0.b6` | 0.263 | nan | nan |
| `up_blocks.0.a0.b7` | 0.417 | nan | nan |
| `up_blocks.0.a0.b8` | 0.233 | nan | nan |
| `up_blocks.0.a0.b9` | 0.019 | nan | nan |
| `up_blocks.0.a1.b0` | 0.529 | nan | nan |
| `up_blocks.0.a1.b1` | 0.738 | nan | nan |
| `up_blocks.0.a1.b2` | 0.632 | nan | nan |
| `up_blocks.0.a1.b3` | 0.516 | nan | nan |
| `up_blocks.0.a1.b4` | 0.472 | nan | nan |
| `up_blocks.0.a1.b5` | 0.548 | nan | nan |
| `up_blocks.0.a1.b6` | 0.374 | nan | nan |
| `up_blocks.0.a1.b7` | 0.331 | nan | nan |
| `up_blocks.0.a1.b8` | 0.195 | nan | nan |
| `up_blocks.0.a1.b9` | 0.044 | nan | nan |
| `up_blocks.0.a2.b0` | 0.265 | nan | nan |
| `up_blocks.0.a2.b1` | 0.426 | nan | nan |
| `up_blocks.0.a2.b2` | 0.060 | nan | nan |
| `up_blocks.0.a2.b3` | 0.436 | nan | nan |
| `up_blocks.0.a2.b4` | 0.427 | nan | nan |
| `up_blocks.0.a2.b5` | 0.381 | nan | nan |
| `up_blocks.0.a2.b6` | 0.574 | nan | nan |
| `up_blocks.0.a2.b7` | 0.270 | nan | nan |
| `up_blocks.0.a2.b8` | 0.029 | nan | nan |
| `up_blocks.0.a2.b9` | 0.018 | nan | nan |
| `up_blocks.1.a0.b0` | 0.315 | nan | nan |
| `up_blocks.1.a0.b1` | 0.064 | nan | nan |
| `up_blocks.1.a1.b0` | 0.074 | nan | nan |
| `up_blocks.1.a1.b1` | 0.024 | nan | nan |
| `up_blocks.1.a2.b0` | 0.024 | nan | nan |
| `up_blocks.1.a2.b1` | 0.020 | nan | nan |
