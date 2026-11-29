"""Run 62: merge shards of a lab and score both domains. usage: analyse.py lab07 [lab08 ...]
Real: Board (photo bootstrap) deltas vs D1. Generated: class-macro per set (VOC-Sim, COCO-Cap) deltas vs D1 and V0,
with a paired image bootstrap (1,000). 'both' = real Δ vs D1 >= -0.003 and generated Δ vs V0 >= 0 on both sets."""
import sys, json; sys.path.insert(0, "scripts")
from pathlib import Path
import numpy as np
from lab59_lib import load_dev, Board
OUT = Path("/home/shafa/sg_comp/tmp/r62"); rng = np.random.default_rng(0)
X = load_dev()
for lab in sys.argv[1:]:
    R, G = {}, {}
    for f in OUT.glob(f"{lab}_real_*.json"): R.update(json.load(open(f)))
    for f in OUT.glob(f"{lab}_gen_*.json"): G.update(json.load(open(f)))
    names = [k for k in next(iter(G.values())) if k != "key"] if G else [k for k in next(iter(R.values())) if k != "key"]
    print(f"\n===== {lab}: real {len(R)} items, generated {len(G)} images")
    B = Board([x for x in X if x["id"] in R]) if R else None
    if B:
        for iid, r in R.items():
            for k in names: B.add(k, iid, tuple(r[k]))
    gid = sorted(G); gk = {i: G[i]["key"] for i in gid}; W = {ds: rng.integers(0, 1, 1) for ds in ("voc", "coco")}
    def gm(name, ds, idx=None):
        ids = [i for i in gid if gk[i][0] == ds]; ids = ids if idx is None else [ids[j] for j in idx]
        C = sorted({gk[i][1] for i in ids}); I = {c: 0 for c in C}; U = {c: 0 for c in C}
        for i in ids: I[gk[i][1]] += G[i][name][0]; U[gk[i][1]] += G[i][name][1]
        return np.mean([I[c] / max(U[c], 1) for c in C])
    boots = {ds: [rng.integers(0, sum(gk[i][0] == ds for i in gid), sum(gk[i][0] == ds for i in gid)) for _ in range(1000)] for ds in ("voc", "coco")} if G else {}
    def gci(a, b, ds):
        d = [gm(a, ds, ix) - gm(b, ds, ix) for ix in boots[ds]]; return np.percentile(d, [2.5, 97.5])
    print(f"{'method':22s} | real Δ D1 [95%]          sm      ns     | VOC-Sim ΔD1   ΔV0           | COCO-Cap ΔD1  ΔV0           | both")
    for k in names:
        o = f"{k:22s} | "
        okr = True
        if B:
            d = B.delta(k, "D1"); sm = B.delta(k, "D1", lambda x: x["area"] < 0.02)[0] if False else None
            from lab54_lib import SMALL
            dsm = B.delta(k, "D1", lambda x: x["area"] < SMALL)[0]; dns = B.delta(k, "D1", lambda x: x["area"] >= SMALL)[0]
            o += f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] {dsm:+.3f} {dns:+.3f} | "; okr = d[0] >= -0.003
        okg = True
        for ds in ("voc", "coco"):
            if not G: continue
            a, b, v = gm(k, ds), gm("D1", ds), gm("V0", ds); lo, hi = gci(k, "V0", ds) if k not in ("D1", "V0") else (0, 0)
            o += f"{a - b:+.3f}  {a - v:+.3f} [{lo:+.3f},{hi:+.3f}] | "; okg &= a - v >= 0
        print(o + ("YES" if okr and okg and k not in ("D1", "V0") else ""), flush=True)
