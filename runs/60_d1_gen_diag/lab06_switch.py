"""Run 60 lab 06 (exploratory, in-sample): combine the two temperatures without labels.
Real photos want tau 0.6 (small objects), generated images tau 1.0 (extent of large objects). Variants:
  switch a0: D1(tau 0.6) if its own mask area (64x64, >= 0.55) < a0, else D1(tau 1.0)
  blend w:   mm(D1 0.6) * (1 - w) + mm(D1 1.0) * w
  max:       max of the two normalised maps
Part 'real' = run 59's 240 dev photos (Board, vs tau 0.6); part 'gen' = run 60 lab subset (class-macro, vs tau 0.6 and V0)."""
import sys, math, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "scripts")
A0 = (0.05, 0.1, 0.15, 0.2, 0.3); WS = (0.25, 0.5)


def variants(r6, r1):
    m6, m1 = mmt(r6.reshape(-1)), mmt(r1.reshape(-1)); a = float((m6 >= 0.55).float().mean()); V = {"tau 0.6": m6, "tau 1.0": m1}
    for a0 in A0: V[f"switch a0 {a0}"] = m6 if a < a0 else m1
    for w in WS: V[f"blend w {w}"] = (1 - w) * m6 + w * m1
    V["max"] = torch.maximum(m6, m1)
    return V


def mmt(x):
    return (x - x.min()) / (x.max() - x.min()).clamp_min(1e-12)


part = sys.argv[1]
with torch.no_grad():
    if part == "real":
        from lab59_lib import load_dev, Board, item, graph, walk
        X = load_dev(); B = Board(X)
        for i, x in enumerate(X):
            it = item(x); s = it.seed()
            for k, v in variants(walk(graph(it, tau=0.6), s), walk(graph(it, tau=1.0), s)).items():
                B.add(k, x["id"], it.counts(v))
            del it; torch.cuda.empty_cache()
        for k in B.r: print(B.line(k, "tau 0.6"), flush=True)
    else:
        W = Path("/home/shafa/sg_comp/jc_eval43/d160"); DEV = "cuda"; res = {}
        def graph(z, tau):
            G = 0
            for i in range(33):
                q, k = torch.from_numpy(z["q"][i]).to(DEV).float(), torch.from_numpy(z["k"][i]).to(DEV).float()
                G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
            return G / 33
        def walk(G, s, a=0.9, nit=60):
            x = s.reshape(1, -1).T[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
            for n in range(1, nit + 1):
                x = torch.bmm(G, x); r += (a ** n) * x
            return r.mean(0).T[0]
        for ds in ("voc", "coco"):
            for f in sorted(f for f in (W / ds).glob("*.npz") if ".tmp" not in f.name):
                z = np.load(f); s = torch.from_numpy(z["seeds"][1]).float().to(DEV); t = torch.from_numpy(z["truth"]).to(DEV)
                G = graph(z, 0.6); r6 = walk(G, s); del G; G = graph(z, 1.0); r1 = walk(G, s); del G
                V = variants(r6, r1); V["V0"] = mmt(torch.from_numpy(z["V0"][1]).float().to(DEV).reshape(-1))
                for k, v in V.items():
                    m = F.interpolate(v.reshape(1, 1, 64, 64), size=t.shape, mode="bilinear", align_corners=False)[0, 0] >= .55
                    res.setdefault(k, []).append((ds, str(z["cls"]), int((m & t).sum()), int((m | t).sum())))
                torch.cuda.empty_cache()
            print(ds, flush=True)
        def miou(rows, ds):
            rows = [r for r in rows if r[0] == ds]; C = sorted({r[1] for r in rows})
            return np.mean([sum(r[2] for r in rows if r[1] == c) / sum(r[3] for r in rows if r[1] == c) for c in C])
        print(f"{'variant':20s} voc   Δ0.6   ΔV0   | coco  Δ0.6   ΔV0")
        for k in res:
            print(f"{k:20s} " + " | ".join(f"{miou(res[k], d):.3f} {miou(res[k], d) - miou(res['tau 0.6'], d):+.3f} {miou(res[k], d) - miou(res['V0'], d):+.3f}" for d in ("voc", "coco")), flush=True)
        json.dump(res, open("/home/shafa/sg_comp/tmp/r60/lab06_gen.json", "w"))
