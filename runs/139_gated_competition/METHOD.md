# Multi-class method (adopted 2026-12-31, protocol section 145)

Gated competition (`gm10`). Frozen definition: PLAN.md in this folder. Code: `code/xr3.py` (capture, arm `gm10`) and
`code/xrs3.py` (scoring, `gm10 isg`). Results: `result.md` (vs iSeg) and `ablation.txt` (components).

| Set | Ours | iSeg (class list given) | Diff [95% CI] |
|---|---:|---:|---|
| VOC val | 78.1 | 76.6 | +1.5 [+0.02, +2.9] |
| COCO val2017 | 53.8 | 52.1 | +1.7 [+0.5, +2.8] |
| Pascal Context val | 52.9 | 50.8 | +2.1 [+1.3, +3.0] |
