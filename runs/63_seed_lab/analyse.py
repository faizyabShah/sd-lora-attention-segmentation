"""Run 63: merge lab shards; every map vs reference REF (default base|V0, paper 2's method) on real dev photos (Board,
photo bootstrap) and on the generated lab subset (class-macro per set, image bootstrap 1,000)."""
import sys, json; sys.path.insert(0, "scripts")
from pathlib import Path
import numpy as np
from lab59_lib import load_dev, Board
from lab54_lib import SMALL
lab = sys.argv[1]; REF = sys.argv[2] if len(sys.argv) > 2 else "base|V0"; OUT = Path("/home/shafa/sg_comp/tmp/r63"); rng = np.random.default_rng(0)
R, G = {}, {}
for f in OUT.glob(f"{lab}_real_*.json"): R.update(json.load(open(f)))
for f in OUT.glob(f"{lab}_gen_*.json"): G.update(json.load(open(f)))
names = [k for k in next(iter(R.values())) if "|" in k]
print(f"{lab}: real {len(R)} items, generated {len(G)} images; checks: real seed {max(r['chkdiff'] for r in R.values()):.1e}, "
      f"gen seed {max(r['chkdiff'] for r in G.values()):.1e}, gen V0 {max(r['v0diff'] for r in G.values()):.1e}")
X = [x for x in load_dev() if x["id"] in R]; B = Board(X)
for i, r in R.items():
    for k in names: B.add(k, i, tuple(r[k]))
gid = sorted(G); gk = {i: G[i]["key"] for i in gid}
idx = {ds: [i for i in gid if gk[i][0] == ds] for ds in ("voc", "coco")}
boots = {ds: [rng.integers(0, len(v), len(v)) for _ in range(1000)] for ds, v in idx.items()}
def gm(name, ds, ix=None):
    ids = idx[ds] if ix is None else [idx[ds][j] for j in ix]; C = sorted({gk[i][1] for i in ids}); I = dict.fromkeys(C, 0); U = dict.fromkeys(C, 0)
    for i in ids: I[gk[i][1]] += G[i][name][0]; U[gk[i][1]] += G[i][name][1]
    return np.mean([I[c] / max(U[c], 1) for c in C])
print(f"\nreference {REF}: real {B.miou(REF):.3f}, VOC-Sim {gm(REF, 'voc'):.3f}, COCO-Cap {gm(REF, 'coco'):.3f}")
print(f"{'map':18s} | real Δ [95%]              sm     ns    | VOC-Sim Δ [95%]          | COCO-Cap Δ [95%]")
gnames = [k for k in names if k in next(iter(G.values()))] + [k for k in next(iter(G.values())) if "|" in k and k not in names]
for k in gnames:
    o = f"{k:18s} | "
    if k in names:
        d = B.delta(k, REF); o += f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] {B.delta(k, REF, lambda x: x['area'] < SMALL)[0]:+.3f} {B.delta(k, REF, lambda x: x['area'] >= SMALL)[0]:+.3f} | "
    else:
        o += " " * 41 + "| "
    for ds in ("voc", "coco"):
        dd = [gm(k, ds, ix) - gm(REF, ds, ix) for ix in boots[ds]]; o += f"{gm(k, ds) - gm(REF, ds):+.3f} [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}] | "
    print(o, flush=True)
