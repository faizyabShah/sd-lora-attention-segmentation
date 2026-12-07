# Run 90, F on the generated benchmarks (`PLAN.md`, Amendment 2)

Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired image bootstrap (2000). VOC-Sim: 490 images; COCO-Cap: 707 images.

## 1. mIoU

| Arm | VOC-Sim | COCO-Cap |
|---|---:|---:|
| no gate | 0.779 | 0.678 |
| method (L) | 0.813 | 0.744 |
| F | 0.813 | 0.746 |

## 2. Endpoints: Δ(F − L) [95%]

| Set | Δ | Endpoint | Holds |
|---|---|---|---|
| VOC-Sim | +0.000 [-0.000, +0.001] | non-inferiority: lower > −0.010 | yes |
| COCO-Cap | +0.002 [-0.004, +0.010] | non-inferiority: lower > −0.010 | yes |

**PASSED** (both must hold).

## 3. Descriptive: COCO-Cap by word in prompt

- word in prompt (465): -0.000 [-0.006, +0.005]
- word not in prompt (242): +0.003 [-0.004, +0.013]

## 4. Check: L vs run 66 (R2 + filter)

| Set | L | run 66 | diff |
|---|---:|---:|---:|
| VOC-Sim | 0.813 | 0.813 | -0.0002 |
| COCO-Cap | 0.744 | 0.744 | +0.0000 |
