# Run 56 result: D1 CONFIRMED on the fresh conf2 photos (+0.025 [+0.013, +0.037])

Pre-registration `PREREG.md` (2ce1d3dd3). conf2: 80 photos (27 VOC train, 27 Context train, 26 COCO train2017),
221 items, 53 small, scored once. Run 44's pass. Class key (column, class), class-macro mIoU at 0.55, 2,000-sample
paired photo bootstrap.

## 1. Primary

| Map | mIoU | Δ vs `uL|V0` [95%] | VOC | Context | COCO | small | not small | one-sided p | verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `uL|V0` (ours, frozen) | 0.494 | – | 0.657 | 0.446 | 0.480 | – | – | – | – |
| **D1** | **0.520** | **+0.025 [+0.013, +0.037]** | +0.053 | +0.008 | +0.033 | +0.056 | +0.011 | 0.0000 | **confirmed** |

All four rules hold: Δ ≥ +0.02, p < 0.025, every column ≥ 0, and not small ≥ −0.005.

## 2. Descriptive

| Map | Δ vs `uL|V0` [95%] | VOC | Context | COCO |
|---|---|---:|---:|---:|
| D2 (V0 on the mean decoder graph) | +0.019 [+0.008, +0.030] | +0.036 | +0.009 | +0.023 |
| run 52's RWR (single layer) | +0.009 [−0.002, +0.016] | +0.024 | +0.002 | +0.009 |
| D1 without the gate | −0.063 | −0.053 | −0.092 | −0.031 |
| V0 without the gate | −0.080 | −0.076 | −0.097 | −0.059 |

**Pooled with run 54's conf** (160 fresh photos, 435 items): D1 +0.020 [+0.009, +0.029]; VOC +0.032, Context
+0.007, COCO +0.029; small +0.042, not small +0.011.

## 3. Reading and status

- **Across the two fresh sets, D1's gain is +0.013 and +0.025** (pooled +0.020). It is positive in every column of
  both sets, and larger objects never lose.
- **Context gains least** (+0.007 to +0.008).
- **This is the second of two tests.** Run 54's conf missed the bar; this one passes. Taken together, the evidence is
  a consistent gain of about +0.02, not a large one.
- **Before any paper claim:** a separate pre-registered run on run 44's real benchmarks (VOC val, Context val,
  COCO-Object), which would be their second use. Replacing V0 in paper 2 is Faiz's decision.
