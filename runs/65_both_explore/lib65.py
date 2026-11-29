"""Run 65 (exploratory, renyi only): things that work on BOTH real photos and generated images.
Development data, in-sample: real = run 59's dev+conf+conf2 (240 photos, 643 items); generated = run 63's capture of run
43's H1 lab subset (jc_eval43/d162: 60 VOC-Sim + 80 COCO-Cap, with Q/K, per-module 77-token CA, per-module gates).
Every lab yields per-item counts for any number of full-resolution read-outs; analyse.py scores both domains vs a reference.

Item fields: s (gated seed [4096], min-max), g (gate at 64x64 [4096], mean of module gates, min-max), G (D1 graph,
head-wise [8, 4096, 4096]), v0 (paper 2's V0 map [4096]), img (H x W x 3 uint8), t / valid / other (full-res masks),
CA {module: [N, 77]}, gates {module: [N]}, tg, ids; G1 (tau-1 graphs) on demand."""
from __future__ import annotations
import json, math, sys, os
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
DEV = "cuda"; OUT = Path(os.environ.get("LAB_OUT", "/home/shafa/sg_comp/tmp/r65")); GEN = Path("/home/shafa/sg_comp/jc_eval43/d162")


def mmt(x):
    return (x - x.min()) / (x.max() - x.min()).clamp_min(1e-12)


def up64(t):
    side = math.isqrt(t.shape[-1]); return F.interpolate(t.float().reshape(1, 1, side, side), size=(64, 64), mode="bilinear", align_corners=False).reshape(-1)


def walk(G, S, a=0.9, nit=60, kill=None):
    """head-wise sum_n a^n G^n S, head mean; S [4096] or [B, 4096]. kill: bool [4096] pixels zeroed every step (absorbing)."""
    one = S.dim() == 1; S = S.reshape(-1, 4096).float()
    x = S.T[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, nit + 1):
        x = torch.bmm(G, x)
        if kill is not None: x[:, kill] = 0
        r += (a ** n) * x
    r = r.mean(0).T
    return r[0] if one else r


def reseed(G, s, rounds=2, thr=0.55, **kw):
    r = mmt(walk(G, s, **kw)); s = mmt(s)
    for _ in range(rounds):
        r = mmt(walk(G, torch.maximum(s, (r >= thr).float()), **kw))
    return r


def att(q, k, tau):
    q, k = q.to(DEV).float(), k.to(DEV).float(); return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)


class It:
    pass


def items(domain, shard=0, nshard=1, limit=0):
    if domain == "real":
        from lab59_lib import load_dev, item, graph
        from PIL import Image
        X = load_dev()[shard::nshard]
        X = X[:limit] if limit else X
        for x in X:
            it = item(x); o = It(); d = it.d
            o.id, o.key, o.domain = x["id"], x["id"], "real"
            o.s = it.seed().reshape(-1).float(); o.CA = {m: d["ca77"][m] for m in it.order}; o.gates = {m: d["ga"][m] for m in it.order}
            o.g = mmt(sum(up64(d["ga"][m]) for m in it.order)); o.tg = list(it.tg); o.ids = list(d["ids"])
            o.G = graph(it, tau=0.6); o.v0 = it.V0(o.s.reshape(64, 64)).reshape(-1)
            o.Gt = lambda tau, it=it: graph(it, tau=tau)
            o.t, o.valid, o.other = it.t, it.valid, it.other
            img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
            assert img.shape[:2] == o.t.shape, (img.shape, o.t.shape); o.img = img
            yield o
            del it
    else:
        fs = [f for ds in ("voc", "coco") for f in sorted((GEN / ds).glob("*.npz")) if ".tmp" not in f.name][shard::nshard]
        fs = fs[:limit] if limit else fs
        for f in fs:
            z = np.load(f); o = It(); mods = [str(m) for m in z["mods"]]
            o.id, o.key, o.domain = f.stem, [f.parent.name, str(z["cls"])], "gen"
            o.s = mmt(torch.from_numpy(z["seed"]).to(DEV).reshape(-1).float())
            o.CA = {m: torch.from_numpy(z[f"ca|{m}"]).to(DEV).float().sum(0) for m in mods}
            o.gates = {m: torch.from_numpy(z[f"gate|{m}"]).to(DEV) for m in mods}
            o.g = mmt(sum(up64(o.gates[m]) for m in mods)); o.tg = [int(t) for t in z["tg"]]; o.ids = list(z["ids"])
            pairs = [(torch.from_numpy(z["q"][i]), torch.from_numpy(z["k"][i])) for i in range(33)]
            o.Gt = lambda tau, pairs=pairs: sum(att(q, k, tau) for q, k in pairs) / 33
            o.G = o.Gt(0.6)
            v = 0
            for i in range(22, 33):
                H = att(*pairs[i], 1.0); x0 = o.s.reshape(-1, 1)[None].expand(H.shape[0], -1, -1).contiguous()
                v = v + torch.bmm(H, torch.bmm(H, x0)).mean(0)[:, 0]
            o.v0 = v / 11
            o.t = np.asarray(z["truth"], bool); o.valid = np.ones_like(o.t); o.other = np.zeros_like(o.t); o.img = z["image"]
            yield o


def full(m64, shape):
    """64 x 64 map -> full resolution, min-maxed (as lab54's counts)."""
    return mmt(F.interpolate(mmt(m64.reshape(64, 64).float())[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0])


def counts(o, mfull, thr=0.55):
    u = (mfull >= thr).cpu().numpy() if torch.is_tensor(mfull) else mfull >= thr
    t, v = o.t, o.valid
    return [int((u & t & v).sum()), int((u & ~t & v).sum()), int((~u & t & v).sum()), int((u & o.other & v).sum())]


def run(lab, fn, domain, shard, nshard, limit=0):
    """fn(o) -> {name: full-res map (tensor) or ('bin', bool array)}; D1 / R2 / V0 are added."""
    res = {}
    with torch.no_grad():
        for n, o in enumerate(items(domain, shard, nshard, limit)):
            sh = o.t.shape; out = {"V0": full(o.v0, sh), "D1": full(walk(o.G, o.s), sh), "R2": full(reseed(o.G, o.s), sh)}
            out.update(fn(o))
            r = {"key": o.key}
            for k, m in out.items():
                r[k] = counts(o, m[1], 0.5) if isinstance(m, tuple) else counts(o, m)
            res[o.id] = r; del o; torch.cuda.empty_cache()
            if n % 40 == 0: print(domain, shard, n, flush=True)
    (OUT / f"{lab}_{domain}_{shard}.json").write_text(json.dumps(res))
