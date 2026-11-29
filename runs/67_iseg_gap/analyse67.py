"""Run 67: like run 65's analyse.py, plus a column for real items whose photo has >= 2 development items (where
competition can act). Usage: analyse67.py LAB REF"""
import sys, json, os; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
from pathlib import Path
import numpy as np
from lab59_lib import load_dev, Board
from lab54_lib import SMALL
lab = sys.argv[1]; REF = sys.argv[2]; OUT = Path(os.environ.get("LAB_OUT", "/home/shafa/sg_comp/tmp/r67")); rng = np.random.default_rng(0)
R, G = {}, {}
for f in OUT.glob(f"{lab}_real_*.json"): R.update(json.load(open(f)))
for f in OUT.glob(f"{lab}_gen_*.json"): G.update(json.load(open(f)))
X = [x for x in load_dev() if x["id"] in R]; n = {}
for x in X: n[x["img"]] = n.get(x["img"], 0) + 1
multi = {x["id"] for x in X if n[x["img"]] >= 2}
if R:
    names = [k for k in next(iter(R.values())) if k != "key"]; B = Board(X)
    for i, r in R.items():
        for k in names: B.add(k, i, tuple(r[k]))
    print(f"{lab} real: {len(R)} items / {len(B.photos)} photos ({len(multi)} items in multi-item photos); {REF} {B.miou(REF):.3f}")
    print(f"{'read-out':22s} {'mIoU':>6s} | Δ [95%]                  small  not-sm | multi  | voc    con    coco")
    for k in names:
        d = B.delta(k, REF); f = lambda c: B.delta(k, REF, c)[0]
        print(f"{k:22s} {B.miou(k):.3f} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] {f(lambda x: x['area'] < SMALL):+.3f} {f(lambda x: x['area'] >= SMALL):+.3f} | "
              f"{f(lambda x: x['id'] in multi):+.3f} | " + " ".join(f"{f(lambda x, c=c: x['col'] == c):+.3f}" for c in ("voc", "context", "coco")), flush=True)
if G:
    gid = sorted(G); gk = {i: G[i]["key"] for i in gid}; idx = {ds: [i for i in gid if gk[i][0] == ds] for ds in ("voc", "coco")}
    boots = {ds: [rng.integers(0, len(v), len(v)) for _ in range(1000)] for ds, v in idx.items()}
    def gm(name, ds, ix=None):
        ids = idx[ds] if ix is None else [idx[ds][j] for j in ix]; C = sorted({gk[i][1] for i in ids}); I = dict.fromkeys(C, 0); U = dict.fromkeys(C, 0)
        for i in ids:
            tp, fp, fn = G[i][name][:3]; I[gk[i][1]] += tp; U[gk[i][1]] += tp + fp + fn
        return np.mean([I[c] / max(U[c], 1) for c in C])
    names = [k for k in next(iter(G.values())) if k != "key"]
    print(f"\n{lab} generated: {len(G)} images")
    for k in names:
        o = f"{k:22s}"
        for ds in ("voc", "coco"):
            dd = [gm(k, ds, ix) - gm(REF, ds, ix) for ix in boots[ds]]
            o += f" | {gm(k, ds):.3f} Δ {gm(k, ds) - gm(REF, ds):+.3f} [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}]"
        print(o, flush=True)
