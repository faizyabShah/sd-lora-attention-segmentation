"""Run 65: merge a lab's shards; every read-out vs REF (default V0 = paper 2's method) on real dev photos (Board, photo
bootstrap, class key (column, class)) and on the generated lab subset (class-macro per set, image bootstrap 1,000).
'both' marks real Δ > 0 with its interval above 0 and generated Δ >= 0 on both sets."""
import sys, json; sys.path.insert(0, "scripts")
from pathlib import Path
import numpy as np
from lab59_lib import load_dev, Board
from lab54_lib import SMALL
lab = sys.argv[1]; REF = sys.argv[2] if len(sys.argv) > 2 else "V0"; OUT = Path(__import__("os").environ.get("LAB_OUT", "/home/shafa/sg_comp/tmp/r65")); rng = np.random.default_rng(0)
R, G = {}, {}
for f in OUT.glob(f"{lab}_real_*.json"): R.update(json.load(open(f)))
for f in OUT.glob(f"{lab}_gen_*.json"): G.update(json.load(open(f)))
names = [k for k in next(iter(R.values())) if k != "key"]
B = Board([x for x in load_dev() if x["id"] in R])
for i, r in R.items():
    for k in names: B.add(k, i, tuple(r[k]))
gid = sorted(G); gk = {i: G[i]["key"] for i in gid}; idx = {ds: [i for i in gid if gk[i][0] == ds] for ds in ("voc", "coco")}
boots = {ds: [rng.integers(0, len(v), len(v)) for _ in range(1000)] for ds, v in idx.items()}
def gm(name, ds, ix=None):
    ids = idx[ds] if ix is None else [idx[ds][j] for j in ix]; C = sorted({gk[i][1] for i in ids}); I = dict.fromkeys(C, 0); U = dict.fromkeys(C, 0)
    for i in ids:
        tp, fp, fn = G[i][name][:3]; I[gk[i][1]] += tp; U[gk[i][1]] += tp + fp + fn
    return np.mean([I[c] / max(U[c], 1) for c in C])
print(f"{lab}: real {len(R)} items / {len(B.photos)} photos, generated {len(G)} images; reference {REF}: real {B.miou(REF):.3f}, "
      f"VOC-Sim {gm(REF, 'voc'):.3f}, COCO-Cap {gm(REF, 'coco'):.3f}")
print(f"{'read-out':26s} | real Δ [95%]              sm     ns    | VOC-Sim Δ [95%]          | COCO-Cap Δ [95%]         | both")
for k in names:
    d = B.delta(k, REF); o = f"{k:26s} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] {B.delta(k, REF, lambda x: x['area'] < SMALL)[0]:+.3f} {B.delta(k, REF, lambda x: x['area'] >= SMALL)[0]:+.3f} | "
    ok = d[1] > 0
    for ds in ("voc", "coco"):
        dd = [gm(k, ds, ix) - gm(REF, ds, ix) for ix in boots[ds]]; x = gm(k, ds) - gm(REF, ds); ok &= x >= 0
        o += f"{x:+.3f} [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}] | "
    print(o + ("YES" if ok and k != REF else ""), flush=True)
