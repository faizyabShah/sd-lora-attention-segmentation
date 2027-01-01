# Run 142 result: selective self-attention gate — nothing selected (dev)

Gain over `cur` (gm10), mIoU isg, dev sets (`dev.txt`); gate diagnostics in `dev_gate_diag.txt`.

| Arm | Context dev | VOC v13 | COCO dev | min |
|---|---|---|---|---|
| LcPg8 (reference) | +3.1 | −0.1 | +0.9 | −0.1 |
| SApr8 (reference, run 141) | +2.5 | +0.4 | +0.5 | +0.4 |
| NBf anchors + top-5% neighbourhood, fill | +0.0 | −0.7 | −0.1 | −0.7 |
| NBfs fill + fade outside | −13.5 | −16.1 | −8.7 | −16.1 |
| NBg3 3 growth rounds, fill | −0.1 | −2.6 | −2.9 | −2.9 |
| NBg3s 3 rounds, fill + fade | −8.8 | −13.3 | −8.7 | −13.3 |
| NBs anchors from gate × seed, fill + fade | −12.1 | −23.8 | −8.5 | −23.8 |
| NBa adaptive growth, fill + fade | −3.7 | −10.0 | −6.5 | −10.0 |
| SPk sparse (top-5%) propagation | −0.8 | −0.6 | −0.1 | −0.8 |
| SPk8 SPk + LcPg8 | +2.5 | −0.9 | +0.8 | −0.9 |
| NBfs8 NBfs + LcPg8 | −10.5 | −15.9 | −8.2 | −15.9 |
| NBa8 NBa + LcPg8 | +1.0 | −9.5 | −6.2 | −9.5 |

Rule (largest minimum ≥ +0.3 among the ten new arms): **nothing selected**; no fresh sets drawn.

What the diagnostics show:
- Filling the neighbourhood changes little: the gate is already high on the object's core (NBf gate on own 0.61 → 0.63).
- Fading outside the region removes false gate (gate on the rest 0.36 → 0.08 Context) but also most of the true object
  (gate on own 0.61 → 0.42): a 5% + 5% region is smaller than most objects and stuff regions.
- Growing the region through self-attention leaks into other listed objects (AUC vs other listed 0.88 → 0.83 NBa, 0.96 →
  0.84 VOC), so growth cannot find the object's extent by itself.
- Sparse propagation ≈ dense propagation (SPk ≈ SApr, SPk8 ≈ SApr8): SApr8's dev gain comes from LcPg8's competition
  suppression, not from self-attention.
