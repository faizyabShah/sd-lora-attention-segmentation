# Run 76 stage A: ungated seed and graph on dev76 (`PLAN.md`)

Class-macro mIoU at 0.55 on the 64 x 64 map (no filter, no gate). Score = mean of the VOC and COCO columns. Rule A: best score; run 75's configuration kept if within 0.010; ties to smaller t, input, module count.


## sd15 (136 items: 58 VOC, 78 COCO; 60 candidates)

Run 75 configuration: score 0.618 (rank 4). Best: 0.628. SD 1.5 is a control (not selected).

| # | t / input | seed modules | graph | VOC | COCO | score | seed only VOC / COCO |
|---|---|---|---|---:|---:|---:|---|
| 1 | t50_px512 | r8-16-64 | up3 | 0.667 | 0.588 | 0.628 | 0.355 / 0.364 |
| 2 | t50_px512 | r8-16-32-64 | up3 | 0.680 | 0.575 | 0.627 | 0.320 / 0.370 |
| 3 | t50_px512 | r8-16 | up3 | 0.652 | 0.591 | 0.621 | 0.362 / 0.385 |
| 4 | t100_px512 | r8-16-64 | up3 | 0.667 | 0.570 | 0.618 | 0.380 / 0.375 | ← run 75
| 5 | t200_px512 | r8-16-32-64 | up3 | 0.672 | 0.557 | 0.615 | 0.374 / 0.408 |
| 6 | t100_px512 | r8-16-32 | up3 | 0.645 | 0.576 | 0.611 | 0.341 / 0.377 |
| 7 | t50_px512 | r8-16-32 | up3 | 0.641 | 0.577 | 0.609 | 0.320 / 0.377 |
| 8 | t100_px512 | r8-16-32-64 | up3 | 0.659 | 0.558 | 0.608 | 0.361 / 0.384 |
| 9 | t100_px512 | r8-16 | up3 | 0.640 | 0.573 | 0.607 | 0.377 / 0.384 |
| 10 | t200_px512 | r8-16-64 | up3 | 0.663 | 0.546 | 0.605 | 0.387 / 0.395 |
| 11 | t200_px512 | r8-16-32 | up3 | 0.619 | 0.580 | 0.600 | 0.348 / 0.398 |
| 12 | t200_px512 | r8-16 | up3 | 0.613 | 0.573 | 0.593 | 0.388 / 0.396 |

Best candidate per t / input:

| t / input | best seed modules · graph | score |
|---|---|---:|
| t50_px512 | r8-16-64 · up3 | 0.628 |
| t100_px512 | r8-16-64 · up3 | 0.618 |
| t200_px512 | r8-16-32-64 · up3 | 0.615 |
| t400_px512 | r8-16 · up3 | 0.558 |

Single cross-attention modules, seed only, t100_px512:

| module | VOC | COCO | mean |
|---|---:|---:|---:|
| `mid_block.a0.b0` | 0.279 | 0.288 | 0.283 |
| `up_blocks.1.a0.b0` | 0.115 | 0.225 | 0.170 |
| `down_blocks.2.a0.b0` | 0.165 | 0.158 | 0.162 |
| `down_blocks.2.a1.b0` | 0.127 | 0.185 | 0.156 |
| `up_blocks.1.a1.b0` | 0.081 | 0.124 | 0.102 |
| `down_blocks.1.a0.b0` | 0.069 | 0.045 | 0.057 |
| `up_blocks.1.a2.b0` | 0.034 | 0.070 | 0.052 |
| `up_blocks.2.a2.b0` | 0.038 | 0.031 | 0.034 |
| `up_blocks.2.a1.b0` | 0.026 | 0.021 | 0.024 |
| `up_blocks.3.a0.b0` | 0.015 | 0.014 | 0.015 |
| `down_blocks.0.a0.b0` | 0.011 | 0.007 | 0.009 |
| `up_blocks.2.a0.b0` | 0.007 | 0.007 | 0.007 |
| `down_blocks.1.a1.b0` | 0.007 | 0.006 | 0.007 |
| `down_blocks.0.a1.b0` | 0.005 | 0.003 | 0.004 |
| `up_blocks.3.a2.b0` | 0.003 | 0.004 | 0.003 |
| `up_blocks.3.a1.b0` | 0.002 | 0.004 | 0.003 |

## sd21 (136 items: 58 VOC, 78 COCO; 60 candidates)

Run 75 configuration: score 0.543 (rank 26). Best: 0.624. **Chosen (rule A): t50_px512 · r8-16 · graph up3**

| # | t / input | seed modules | graph | VOC | COCO | score | seed only VOC / COCO |
|---|---|---|---|---:|---:|---:|---|
| 1 | t50_px512 | r8-16 | up3 | 0.660 | 0.588 | 0.624 | 0.399 / 0.391 |
| 2 | t50_px512 | r16 | up3 | 0.645 | 0.589 | 0.617 | 0.386 / 0.386 |
| 3 | t200_px512 | r8-16 | up3 | 0.663 | 0.557 | 0.610 | 0.417 / 0.409 |
| 4 | t100_px512 | r8-16 | up3 | 0.650 | 0.570 | 0.610 | 0.405 / 0.385 |
| 5 | t100_px512 | r16 | up3 | 0.642 | 0.573 | 0.608 | 0.390 / 0.379 |
| 6 | t200_px512 | r16 | up3 | 0.658 | 0.555 | 0.606 | 0.408 / 0.400 |
| 7 | t50_px512 | r16-32 | up3 | 0.608 | 0.591 | 0.600 | 0.330 / 0.350 |
| 8 | t200_px512 | r16-32 | up3 | 0.627 | 0.570 | 0.599 | 0.342 / 0.394 |
| 9 | t50_px512 | r8-16-32 | up3 | 0.608 | 0.585 | 0.596 | 0.337 / 0.351 |
| 10 | t200_px512 | r8-16-32 | up3 | 0.624 | 0.568 | 0.596 | 0.349 / 0.395 |
| 11 | t100_px512 | r8-16-32 | up3 | 0.600 | 0.589 | 0.594 | 0.339 / 0.357 |
| 12 | t100_px512 | r16-32 | up3 | 0.595 | 0.593 | 0.594 | 0.333 / 0.356 |
| 26 | t100_px512 | r8-16-64 | up3 | 0.585 | 0.500 | 0.543 | 0.267 / 0.297 | ← run 75

Best candidate per t / input:

| t / input | best seed modules · graph | score |
|---|---|---:|
| t50_px512 | r8-16 · up3 | 0.624 |
| t200_px512 | r8-16 · up3 | 0.610 |
| t100_px512 | r8-16 · up3 | 0.610 |
| t400_px512 | r16 · up3 | 0.560 |

Single cross-attention modules, seed only, t100_px512:

| module | VOC | COCO | mean |
|---|---:|---:|---:|
| `down_blocks.2.a0.b0` | 0.248 | 0.255 | 0.252 |
| `up_blocks.1.a1.b0` | 0.174 | 0.254 | 0.214 |
| `down_blocks.2.a1.b0` | 0.191 | 0.210 | 0.200 |
| `up_blocks.1.a0.b0` | 0.136 | 0.156 | 0.146 |
| `up_blocks.1.a2.b0` | 0.111 | 0.167 | 0.139 |
| `mid_block.a0.b0` | 0.143 | 0.080 | 0.112 |
| `down_blocks.1.a0.b0` | 0.083 | 0.086 | 0.085 |
| `up_blocks.2.a1.b0` | 0.042 | 0.088 | 0.065 |
| `up_blocks.2.a2.b0` | 0.050 | 0.067 | 0.058 |
| `down_blocks.1.a1.b0` | 0.043 | 0.037 | 0.040 |
| `down_blocks.0.a0.b0` | 0.020 | 0.028 | 0.024 |
| `up_blocks.2.a0.b0` | 0.025 | 0.019 | 0.022 |
| `up_blocks.3.a2.b0` | 0.005 | 0.005 | 0.005 |
| `up_blocks.3.a0.b0` | 0.005 | 0.004 | 0.004 |
| `down_blocks.0.a1.b0` | 0.004 | 0.004 | 0.004 |
| `up_blocks.3.a1.b0` | 0.002 | 0.002 | 0.002 |

## sdxl (136 items: 58 VOC, 78 COCO; 144 candidates)

Run 75 configuration: score 0.390 (rank 84). Best: 0.481. **Chosen (rule A): t100_px1024 · low|all · graph first**

| # | t / input | seed modules | graph | VOC | COCO | score | seed only VOC / COCO |
|---|---|---|---|---:|---:|---:|---|
| 1 | t100_px1024 | low|all | first | 0.506 | 0.457 | 0.481 | 0.361 / 0.379 |
| 2 | t100_px1024 | low|all | all | 0.504 | 0.458 | 0.481 | 0.361 / 0.379 |
| 3 | t100_px768 | low|all | first | 0.537 | 0.424 | 0.481 | 0.401 / 0.363 |
| 4 | t50_px1024 | low|all | all | 0.497 | 0.461 | 0.479 | 0.347 / 0.376 |
| 5 | t100_px768 | low|all | all | 0.525 | 0.431 | 0.478 | 0.401 / 0.363 |
| 6 | t50_px768 | low|all | first | 0.523 | 0.432 | 0.477 | 0.385 / 0.365 |
| 7 | t50_px1024 | low|all | first | 0.499 | 0.455 | 0.477 | 0.347 / 0.376 |
| 8 | t50_px768 | low|all | all | 0.517 | 0.434 | 0.475 | 0.385 / 0.365 |
| 9 | t200_px1024 | low|all | first | 0.502 | 0.448 | 0.475 | 0.387 / 0.390 |
| 10 | t200_px1024 | low-high|all | first | 0.508 | 0.442 | 0.475 | 0.376 / 0.390 |
| 11 | t200_px768 | low|all | first | 0.546 | 0.401 | 0.474 | 0.424 / 0.367 |
| 12 | t200_px1024 | low|first | first | 0.578 | 0.370 | 0.474 | 0.442 / 0.327 |
| 84 | t100_px1024 | low-high|first | first | 0.445 | 0.334 | 0.390 | 0.332 / 0.276 | ← run 75

Best candidate per t / input:

| t / input | best seed modules · graph | score |
|---|---|---:|
| t100_px1024 | low|all · first | 0.481 |
| t100_px768 | low|all · first | 0.481 |
| t50_px1024 | low|all · all | 0.479 |
| t50_px768 | low|all · first | 0.477 |
| t200_px1024 | low|all · first | 0.475 |
| t200_px768 | low|all · first | 0.474 |
| t400_px1024 | low|first · first | 0.469 |
| t50_px512 | low|all · all | 0.459 |
| t100_px512 | low|all · all | 0.456 |
| t200_px512 | low|all · all | 0.437 |
| t400_px768 | low|all · all | 0.436 |
| t400_px512 | low-high|all · all | 0.365 |

Single cross-attention modules, seed only, t100_px1024:

| module | VOC | COCO | mean |
|---|---:|---:|---:|
| `up_blocks.0.a0.b1` | 0.340 | 0.300 | 0.320 |
| `up_blocks.0.a0.b0` | 0.316 | 0.250 | 0.283 |
| `up_blocks.0.a0.b2` | 0.237 | 0.297 | 0.267 |
| `up_blocks.0.a1.b1` | 0.227 | 0.284 | 0.256 |
| `mid_block.a0.b4` | 0.280 | 0.227 | 0.253 |
| `down_blocks.2.a1.b0` | 0.283 | 0.215 | 0.249 |
| `down_blocks.2.a1.b4` | 0.237 | 0.257 | 0.247 |
| `down_blocks.2.a1.b8` | 0.261 | 0.231 | 0.246 |
| `up_blocks.0.a0.b3` | 0.215 | 0.266 | 0.241 |
| `mid_block.a0.b3` | 0.268 | 0.211 | 0.240 |
| `mid_block.a0.b8` | 0.311 | 0.161 | 0.236 |
| `down_blocks.2.a1.b7` | 0.205 | 0.258 | 0.231 |
| `down_blocks.2.a1.b2` | 0.234 | 0.226 | 0.230 |
| `up_blocks.0.a0.b4` | 0.200 | 0.251 | 0.226 |
| `down_blocks.2.a1.b3` | 0.238 | 0.202 | 0.220 |
| `down_blocks.2.a1.b9` | 0.257 | 0.179 | 0.218 |
| `up_blocks.0.a0.b5` | 0.206 | 0.225 | 0.216 |
| `down_blocks.2.a1.b1` | 0.250 | 0.179 | 0.215 |
| `up_blocks.0.a1.b3` | 0.164 | 0.257 | 0.210 |
| `up_blocks.0.a1.b0` | 0.189 | 0.230 | 0.209 |
| `mid_block.a0.b6` | 0.261 | 0.153 | 0.207 |
| `up_blocks.0.a1.b2` | 0.177 | 0.225 | 0.201 |
| `up_blocks.0.a1.b7` | 0.206 | 0.193 | 0.200 |
| `up_blocks.0.a1.b5` | 0.169 | 0.229 | 0.199 |
| `up_blocks.0.a0.b8` | 0.190 | 0.202 | 0.196 |
| `up_blocks.0.a0.b7` | 0.199 | 0.183 | 0.191 |
| `mid_block.a0.b5` | 0.243 | 0.137 | 0.190 |
| `mid_block.a0.b2` | 0.194 | 0.180 | 0.187 |
| `up_blocks.0.a1.b4` | 0.165 | 0.209 | 0.187 |
| `mid_block.a0.b0` | 0.212 | 0.139 | 0.176 |
| `down_blocks.2.a0.b6` | 0.208 | 0.122 | 0.165 |
| `down_blocks.2.a1.b5` | 0.151 | 0.178 | 0.164 |
| `mid_block.a0.b1` | 0.179 | 0.147 | 0.163 |
| `down_blocks.2.a0.b2` | 0.160 | 0.164 | 0.162 |
| `up_blocks.0.a2.b0` | 0.172 | 0.147 | 0.160 |
| `down_blocks.2.a0.b0` | 0.190 | 0.126 | 0.158 |
| `up_blocks.0.a1.b6` | 0.140 | 0.169 | 0.154 |
| `down_blocks.2.a1.b6` | 0.152 | 0.151 | 0.152 |
| `mid_block.a0.b9` | 0.199 | 0.103 | 0.151 |
| `up_blocks.0.a0.b6` | 0.127 | 0.171 | 0.149 |
| `up_blocks.0.a1.b8` | 0.153 | 0.141 | 0.147 |
| `up_blocks.0.a1.b9` | 0.182 | 0.112 | 0.147 |
| `up_blocks.0.a0.b9` | 0.182 | 0.108 | 0.145 |
| `down_blocks.2.a0.b3` | 0.135 | 0.139 | 0.137 |
| `up_blocks.0.a2.b4` | 0.119 | 0.149 | 0.134 |
| `up_blocks.0.a2.b8` | 0.156 | 0.112 | 0.134 |
| `up_blocks.0.a2.b1` | 0.124 | 0.143 | 0.133 |
| `down_blocks.2.a0.b1` | 0.119 | 0.147 | 0.133 |
| `down_blocks.1.a0.b0` | 0.136 | 0.129 | 0.132 |
| `up_blocks.1.a2.b0` | 0.152 | 0.111 | 0.132 |
| `mid_block.a0.b7` | 0.161 | 0.101 | 0.131 |
| `down_blocks.2.a0.b5` | 0.149 | 0.097 | 0.123 |
| `down_blocks.2.a0.b7` | 0.146 | 0.092 | 0.119 |
| `down_blocks.1.a1.b0` | 0.136 | 0.098 | 0.117 |
| `up_blocks.1.a0.b0` | 0.132 | 0.100 | 0.116 |
| `up_blocks.1.a2.b1` | 0.140 | 0.090 | 0.115 |
| `up_blocks.1.a1.b0` | 0.122 | 0.108 | 0.115 |
| `up_blocks.0.a2.b9` | 0.130 | 0.097 | 0.114 |
| `up_blocks.0.a2.b6` | 0.107 | 0.111 | 0.109 |
| `up_blocks.1.a0.b1` | 0.126 | 0.091 | 0.108 |
| `down_blocks.1.a0.b1` | 0.114 | 0.100 | 0.107 |
| `up_blocks.0.a2.b2` | 0.086 | 0.122 | 0.104 |
| `up_blocks.0.a2.b5` | 0.099 | 0.107 | 0.103 |
| `down_blocks.2.a0.b4` | 0.108 | 0.095 | 0.102 |
| `up_blocks.1.a1.b1` | 0.116 | 0.086 | 0.101 |
| `down_blocks.2.a0.b8` | 0.115 | 0.075 | 0.095 |
| `up_blocks.0.a2.b3` | 0.066 | 0.111 | 0.088 |
| `up_blocks.0.a2.b7` | 0.075 | 0.100 | 0.087 |
| `down_blocks.2.a0.b9` | 0.098 | 0.076 | 0.087 |
| `down_blocks.1.a1.b1` | 0.098 | 0.074 | 0.086 |
