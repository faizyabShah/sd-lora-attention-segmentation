# Run 90, F on the generated benchmarks (`PLAN.md`, Amendment 2)

Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired image bootstrap (50). VOC-Sim: 2 images; COCO-Cap: 2 images.

## 1. mIoU

| Arm | VOC-Sim | COCO-Cap |
|---|---:|---:|
| no gate | 0.897 | 0.803 |
| method (L) | 0.892 | 0.788 |
| F | 0.892 | 0.788 |

## 2. Endpoints: Δ(F − L) [95%]

| Set | Δ | Endpoint | Holds |
|---|---|---|---|
| VOC-Sim | +0.000 [+0.000, +0.000] | non-inferiority: lower > −0.010 | yes |
| COCO-Cap | +0.000 [+0.000, +0.000] | non-inferiority: lower > −0.010 | yes |

**PASSED** (both must hold).

## 3. Descriptive: COCO-Cap by word in prompt

- word in prompt (0): +nan [+nan, +nan]
- word not in prompt (2): +0.000 [+0.000, +0.000]

## 4. Check: L vs run 66 (R2 + filter)

| Set | L | run 66 | diff |
|---|---:|---:|---:|
| VOC-Sim | 0.892 | 0.813 | +0.0785 |
| COCO-Cap | 0.788 | 0.744 | +0.0437 |
