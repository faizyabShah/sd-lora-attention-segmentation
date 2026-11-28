# Run 54 result: the multi-layer decoder graph is NOT confirmed (D1 +0.013, below the +0.02 bar; D2 +0.001)

Pre-registration `PREREG.md` (d12fcc29e). Freeze `FREEZE.md` (eb8d63bf3), committed before conf was scored. 80 + 80
photos from VOC train, Context train and COCO train2017. Run 44's pass, words and profiles. Class key (column, class),
class-macro mIoU at 0.55, 2,000-sample paired photo bootstrap. Cluster.

## 1. Confirmation (conf: 80 photos, 214 items, 62 small; scored once)

| Cell | mIoU | Δ vs `uL|V0` [95%] | VOC | Context | COCO | small | not small | Holm p / level | verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `uL|V0` (ours, frozen) | 0.523 | – | 0.685 | 0.470 | 0.496 | – | – | – | – |
| **D1**: walk with restart on the mean decoder graph | 0.536 | +0.013 [−0.001, +0.024] | +0.006 | +0.007 | +0.023 | +0.024 | +0.015 | 0.035 / 0.0125 | not confirmed |
| **D2**: V0 on the mean decoder graph | 0.525 | +0.001 [−0.008, +0.012] | −0.003 | +0.001 | +0.004 | +0.021 | −0.001 | 0.352 / 0.025 | not confirmed |

D1 fails rules 1 (Δ < +0.02) and the Holm test. It passes rules 2 (every column ≥ 0) and 3 (not small ≥ −0.005).
D2 fails rules 1 and 2.

Descriptive:

| Cell | Δ vs `uL|V0` | VOC | Context | COCO |
|---|---|---:|---:|---:|
| run 52's RWR (single layer) | +0.004 [−0.010, +0.014] | +0.025 | −0.009 | +0.008 |
| D1 without the gate | −0.056 | −0.111 | −0.070 | −0.010 |
| V0 without the gate | −0.060 | −0.095 | −0.066 | −0.033 |

## 2. Reading

- **D1 shrinks to half its dev value:** +0.026 on dev, +0.013 on conf. On conf it still has the same sign in every
  column and in both size groups, so the direction replicates while the size does not.
  Run 52's RWR shrank the same way (+0.010 dev, +0.004 conf), consistent with run 53.
- **D2 does not replicate:** with V0's two steps, the multi-layer graph alone adds nothing.
- **The gate remains the main ingredient:** removing it costs −0.056 to −0.060.
- **Calibration still has the most headroom** (dev oracle per-item threshold +0.106). No label-free read-out tried
  captured it (labs 04, 09).

## 3. Status

Not confirmed. D1 is not promoted and does not go to run 44's benchmarks under this run's rule. Paper 2 stays on V0.
The conf set is now used: a new lab cycle needs a new confirmation set.

## 4. Dev lab summary (in-sample; labs 01–12)

| Lab | Question | Finding |
|---|---|---|
| 01 | failure profile | VOC under-fills (P 0.91, R 0.81); Context spills onto other classes (90% of FP); RWR +0.010 |
| 02 | region voting | −0.02 to −0.15 |
| 03 | two-class walk; oracles | −0.07 to −0.22; oracle threshold +0.106, oracle V0/RWR choice +0.024 |
| 04 | label-free read-outs | robust max, median, hysteresis, mass cut, Otsu: none beat 0.55 |
| 05 | flatten the hotspot | ±0.012 |
| 06 | other seed signals | end-of-text / padding tokens, heads, resolution subsets: ≤ +0.003 |
| 07 | which graph | mean of the 3 decoder 64 × 64 layers: +0.021 to +0.026; encoder / coarse 16 × 16: hurt |
| 08 | refine the graph | plateau +0.018 to +0.029 |
| 09 | conductance sweep cut | fails |
| 10 | gated walk | no gain beyond D1 |
| 11 | fill combinations | trade small vs large; none beats D1 |
| 12 | test-time augmentation | +0.003 at 4× the cost; D1 stable across noise seeds |
