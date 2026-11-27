# Run 52 result: random walk with restart on sharpened self-attention CONFIRMED on 50 fresh photos

Pre-registration `PREREG.md` (0bd07ebe0), freeze `FREEZE.md` (350acb1d0, committed before conf was scored).
COCO train2017 development photos, SD 1.5, T prompt, class-macro mIoU at 0.55, 2,000-sample paired photo bootstrap.
Cluster (Faiz's instruction); every compared map comes from the same capture.

## 1. Confirmation (conf: 50 photos, 89 items, 30 small; scored once)

| Cell | mIoU | Δ vs `T|UL|V0` [95%] | small | not small | Holm (one-sided p / level) | verdict |
|---|---:|---|---|---|---|---|
| `T|UL|V0` (ours, frozen) | 0.535 | – | – | – | – | – |
| **C2**: our seed + RWR (τ 0.6, α 0.95) | **0.573** | **+0.038 [+0.020, +0.051]** | +0.082 | +0.005 | 0.0000 / 0.0125 | **confirmed** |
| **C1**: start-token-normalised seed (β 0.5) + RWR (τ 0.55, α 0.9) | **0.573** | **+0.038 [+0.016, +0.054]** | +0.080 | +0.015 | 0.0010 / 0.0250 | **confirmed** |

Descriptive (no decisions):

| Cell | mIoU | Δ vs `T|UL|V0` | small | not small |
|---|---:|---|---|---|
| `F|UL|V0` | 0.530 | −0.006 [−0.046, +0.045] | +0.070 | −0.047 |
| avg(V0, iSeg's ERS) | 0.547 | +0.012 [−0.009, +0.034] | +0.076 | −0.020 |
| C1's seed with V0 | 0.524 | −0.012 [−0.024, +0.009] | −0.016 | +0.001 |
| C1 without the gate | 0.531 | −0.004 [−0.043, +0.035] | +0.010 | +0.002 |
| C1 vs `F|UL|V0` | | +0.044 [−0.006, +0.079] | +0.010 | +0.062 |
| C2 vs `F|UL|V0` | | +0.044 [−0.005, +0.077] | +0.012 | +0.052 |

## 2. Reading

- **The confirmed ingredient is the propagation:** a random walk with restart on the 64 × 64 self-attention sharpened
  to temperature 0.55–0.6. It gains on small objects (+0.08) without losing larger ones, unlike iSeg's ERS
  (not small −0.020 here; −0.047 in run 51).
- **The start-token normalisation adds nothing on conf** (C1 = C2; its seed with V0 is −0.012). Its dev gain did not
  transfer; C2 is the simpler method.
- **The gate is still required:** without it, C1 is −0.004.
- **`F|UL|V0` did not replicate** here (−0.006); its small-object gain again comes with a not-small loss.

## 3. Status

Exploratory, confirmed once on 50 fresh development photos. Before any paper claim: the run 44 test columns (real
VOC / COCO test), a second backbone, and a check that the gain survives the hierarchy / DenseCRF steps if they are used.

## 4. Dev lab summary (in-sample; labs 01–09)

| Lab | Question | Finding |
|---|---|---|
| 01 | where do our maps fail? | small: peak on the object 80%, but 9% of mass on it; precision 0.44, recall 0.80 |
| 02 | tighten extent | avg(V0, ERS) +0.029; powers, transposed walk, peak affinity fail |
| 03 | our own sharp propagation | lower self-attention temperature works (τ 0.5 × 5 steps + V0: +0.024) |
| 04 | temperature × steps | smooth ridge: τ 0.5 / 8 steps, τ 0.6 / 5–8, τ 0.7 / 3: ≈ +0.035 |
| 05 | random walk with restart | τ 0.6, α 0.95: +0.037, balanced; stop-when-stable fragile |
| 06 | RWR with F prompt | does not stack; 20% of small items still missed (wrong object) |
| 07 | seed variants | start-token normalisation: not-small +0.060, small 0 |
| 08 | partial normalisation | β 0.5: +0.050, small +0.070, not small +0.029 |
| 09 | neighbourhood, gate | whole τ × α grid +0.035 to +0.058; without gate ≤ −0.009 |
