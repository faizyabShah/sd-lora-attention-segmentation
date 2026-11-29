# Run 69: where paper 2's method (R2g) fails, and general fixes (exploratory, real dev 240 photos / 643 items; generated H1 lab 140)

All in-sample on development photos; nothing here is confirmed. Reference R2g = 0.550 class-macro.

## Diagnosis
- diag20 (boundary fixed): failures (IoU < 0.5) 44% real / 13% generated; failures driven by the edge band 1% / 1%.
  81% of real FP pixels lie on other annotated objects; wrong-object failures 23% of items. Not an edge or cut problem.
- diag24 (multi-object photos, 555 items): the wrong-object seeds are background ("stuff") words — road 100%, sky 96%,
  wall 88%, tree 88%, ground 61% — pulled onto the photo's foreground thing (person, building, horse, car, bus). The
  attractor is the largest object only 25% of the time. Different words' raw maps in one photo correlate +0.51 while
  their masks correlate -0.19: the word cross-attention carries a large word-independent component. The gate lowers the
  wrong rate (raw 0.38 -> seed 0.28); the walk raises it again (0.32). Item-mean IoU: stuff 0.291, things 0.645.

## Labs (Δ vs R2g, class-macro [95% photo bootstrap])
| Lab | Read-out | Δ | small / not-small | VOC / Context / COCO | stuff / thing (item mean) |
|---|---|---|---|---|---|
| 21/23 | input 640 px | +0.013 [-0.000, +0.024] | +0.019 / +0.005 | +0.007 / +0.009 / +0.019 | +0.010 / +0.007 |
| 21/23 | input 768 px | +0.020 [+0.002, +0.028] | +0.041 / -0.001 | -0.003 / +0.000 / +0.047 | +0.025 / +0.008 |
| 23 | input 896 px | +0.010 [-0.011, +0.022] | | -0.029 / -0.007 / +0.040 | +0.025 / -0.003 |
| 23 | input 1024 px | -0.009 [-0.031, +0.006] | | -0.043 / -0.039 / +0.031 | +0.026 / -0.021 |
| 21 | 512 + 768 average | +0.011 [+0.002, +0.015] | +0.009 / +0.004 | | |
| 22 | caption-frequent competitor words in prompt (4-24) | +0.002..+0.004, CI spans 0 | | | |
| 25 | word / (generic mean + its mean), 8 neutral words | -0.012 [-0.021, +0.009] | +0.012 / -0.017 | -0.025 / +0.010 / -0.027 | **+0.064** / -0.004 |
| 25 | z score vs generic words | -0.010 [-0.025, +0.008] | | -0.042 / +0.016 / -0.023 | +0.056 / -0.050 |
| 25 | subtract generic / "photograph" token | -0.010 .. -0.064 | | | |

Resolution is an inverted U (peak 768); the gain is COCO and small objects, VOC loses beyond 640. Removing the
word-independent component fixes stuff words but hurts things. Neither is a general win as is.

## Both-domain labs 26-27 (real dev + generated H1 lab; Δ vs R2g | vs D1 = one walk, no re-seeding, no filter)
| Read-out | real | VOC-Sim | COCO-Cap | vs D1 real / VOC-Sim / COCO-Cap |
|---|---|---|---|---|
| Sinkhorn graph (doubly stochastic) + R2g tail | -0.005 [-0.008, -0.001] | +0.002 | +0.007 | +0.015 / +0.036 / +0.020 |
| symmetrised graph + R2g tail | -0.010 [-0.014, -0.004] | -0.001 | +0.017 [+0.003, +0.029] | |
| seed / in-degree^0.5 + R2g tail | -0.004 [-0.006, -0.000] | -0.005 | +0.012 | |
| start-token-renormalised seed + R2g tail | -0.030 (small -0.075, not-small +0.007) | +0.020 | +0.001 | |
| spectral-segment read-out, K = 8/16/32 (replaces re-seeding + filter) | -0.199 / -0.097 / -0.038 | -0.110 / -0.035 / -0.032 | -0.289 / -0.069 / -0.026 | all fail |
None beats R2g on all three; hub correction helps generated, costs real; segment read-out fails everywhere.
Component check (run 66, full benchmarks): re-seeding vs one walk is positive on all five sets (R2 - D1: VOC-Sim +0.022,
COCO-Cap +0.004 [-0.004, +0.011], VOC +0.021, Context +0.010, COCO-Obj +0.008); the guided filter on R2 is generated-only
(+0.011 / +0.007 generated, +0.001 / +0.001 / 0.000 real).

## Lab 28: one graph recipe for both domains (scripts/jc_ug69.py)
Every image (real photo or generated image) is VAE-encoded, noised to t, one UNet pass with "A photograph of a <word>";
graph = the 3 decoder top-level self-attention layers, as on real photos. Seed and gate unchanged. Generated images
normally use the mean of 33 maps from denoising steps 10-20. Real t = 100 reproduces the stored counts exactly.
| Graph | Tail | real | VOC-Sim | COCO-Cap |
|---|---|---|---|---|
| t = 100 (unified) | one walk, vs D1 | +0.000 | -0.001 | -0.001 |
| t = 100 (unified) | re-seeding, vs D1 | +0.017 [+0.012, +0.023] | +0.014 [-0.004, +0.028] | +0.017 [+0.003, +0.037] |
| t = 100 (unified) | re-seeding + filter, vs D1 | +0.019 | +0.027 | +0.029 |
| t = 100 (unified) | re-seeding + filter, vs R2g | +0.000 | -0.007 [-0.024, +0.010] | +0.016 [-0.003, +0.044] |
| t = 300 / 500 / 700 | re-seeding + filter, vs R2g | -0.020 / -0.073 / -0.196 | -0.007 / -0.004 / -0.058 | +0.007 / -0.009 / -0.087 |
| mean of the four | re-seeding + filter, vs R2g | -0.089 | -0.011 | -0.004 |
The graph source is not the domain gap: on one recipe the plain walk is unchanged on generated, and re-seeding is
positive in all three (+0.014 to +0.017). Low noise (t = 100) is best in both domains. The filter still adds only
+0.002 on real (generated +0.013 / +0.012): real errors are wrong objects, not edges (diag20).
