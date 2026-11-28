# Run 61, real part: Test R on conf3 (`PREREG.md`)

201 items, 80 photos; switch fires on 0.44 of items voc 0.33, context 0.52, coco 0.33.

| Map | mIoU |
|---|---:|
| D1 | 0.536 |
| tau1 | 0.526 |
| S | 0.540 |
| V0 | 0.526 |

```
tau1                           0.526  Δ -0.010 [-0.020, +0.012]  sm -0.066  ns +0.008  | voc +0.019  con +0.000  coc -0.040
S                              0.540  Δ +0.004 [-0.002, +0.010]  sm -0.003  ns +0.006  | voc +0.015  con +0.002  coc -0.001
V0                             0.526  Δ -0.010 [-0.021, +0.005]  sm -0.063  ns +0.005  | voc +0.005  con +0.008  coc -0.041
S                              0.540  Δ +0.014 [-0.000, +0.025]  sm +0.060  ns +0.001  | voc +0.011  con -0.005  coc +0.041
```

**Test R:** S − D1 = +0.004, one-sided 95% lower bound -0.001 (> −0.010: yes) → **PASS**.
