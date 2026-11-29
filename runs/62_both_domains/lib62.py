"""Run 62 (exploratory lab): one propagation rule for both real photos and generated images, no size switch.
Development only: real = run 59's dev+conf+conf2 (240 photos); generated = run 60's lab subset of run 43's H1 (140 images).
Each lab writes per-item results for its shard to tmp/r62/<lab>_<domain>_<shard>.json; analyse.py merges and scores.
Methods get (Gs, s): Gs = {tau: head-wise graph [8, 4096, 4096]}, s = gated seed [4096]; return a [4096] map."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
OUT = Path("/home/shafa/sg_comp/tmp/r62"); GEN = Path("/home/shafa/sg_comp/jc_eval43/d160"); DEV = "cuda"


def mmt(x):
    return (x - x.min()) / (x.max() - x.min()).clamp_min(1e-12)


def hw(G, X):
    """head-wise G @ X; X [4096, B] -> [8, 4096, B]."""
    return torch.bmm(G, X[None].expand(G.shape[0], -1, -1).contiguous() if X.dim() == 2 else X)


def walk(G, s, a=0.9, nit=60):
    x = s.reshape(-1, 1).float()[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, nit + 1):
        x = torch.bmm(G, x); r += (a ** n) * x
    return r.mean(0)[:, 0]


def gen_graph(z, tau):
    G = 0
    for i in range(33):
        q, k = torch.from_numpy(z["q"][i]).to(DEV).float(), torch.from_numpy(z["k"][i]).to(DEV).float()
        G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
    return G / 33


def items(domain, shard, nshard):
    """yields (id, key, graph_fn(tau), seed[4096], score_fn(map) -> json-able, V0 map or None)."""
    if domain == "real":
        from lab59_lib import load_dev, item, graph
        X = load_dev()
        for x in X[shard::nshard]:
            it = item(x); s = it.seed().reshape(-1).float()
            yield x["id"], x["id"], (lambda tau, it=it: graph(it, tau=tau)), s, (lambda m, it=it: [int(c) for c in it.counts(m.reshape(64, 64))]), it.V0(s)
            del it
    else:
        fs = [f for ds in ("voc", "coco") for f in sorted((GEN / ds).glob("*.npz")) if ".tmp" not in f.name]
        for f in fs[shard::nshard]:
            z = np.load(f); t = torch.from_numpy(z["truth"]).to(DEV); ds = f.parent.name
            def score(m, t=t):
                u = F.interpolate(mmt(m.float()).reshape(1, 1, 64, 64), size=t.shape, mode="bilinear", align_corners=False)[0, 0] >= 0.55
                return [int((u & t).sum()), int((u | t).sum())]
            yield f.stem, [ds, str(z["cls"])], (lambda tau, z=z: gen_graph(z, tau)), torch.from_numpy(z["seeds"][1]).float().reshape(-1).to(DEV), \
                score, torch.from_numpy(z["V0"][1]).float().reshape(-1).to(DEV)


def run(lab, methods, taus, domain, shard, nshard):
    """methods: {name: f(Gs, s) -> map}; always adds D1 and V0."""
    res = {}
    with torch.no_grad():
        for n, (iid, key, gfn, s, score, v0) in enumerate(items(domain, shard, nshard)):
            Gs = {t: gfn(t) for t in taus}; r = {"key": key, "D1": score(walk(Gs[0.6], s)), "V0": score(v0)}
            for nm, f in methods.items():
                r[nm] = score(f(Gs, s))
            res[iid] = r; del Gs; torch.cuda.empty_cache()
            if n % 20 == 0:
                print(domain, shard, n, flush=True)
    (OUT / f"{lab}_{domain}_{shard}.json").write_text(json.dumps(res))
