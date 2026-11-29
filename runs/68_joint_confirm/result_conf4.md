# Run 68, real part: Test J on conf4 (`PREREG.md`)

199 items, 80 photos.

| Map | mIoU |
|---|---:|
| R2g | 0.536 |
| JT | 0.541 |

```
JT                             0.541  Δ +0.005 [-0.002, +0.012]  sm -0.005  ns +0.010  | voc -0.000  con +0.012  coc -0.004
```

**Test J:** JT − R2g = +0.005 [-0.002, +0.012], one-sided p 0.0645 (< 0.05: no); not-small Δ +0.010 (≥ −0.005: yes); small Δ -0.005 → **FAIL**.
