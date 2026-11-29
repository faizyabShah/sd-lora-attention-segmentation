"""Run 63 lab 10 (exploratory, both domains, in-sample): seed variants, each propagated by V0, D1 and re-seeding x2.
Diagnosis: on generated images the target's cross-attention fires on the telling part. The start token takes ~95% of
every pixel's attention, so the target's raw share mixes "how much this pixel attends to content at all" with "how much
to the target". Variants:
  base      mean over modules of up64(A_tgt * gate), min-max   (= our seed)
  noSOT     A_tgt / (1 - A_SOT)                    share of the target among the non-start tokens
  content   A_tgt / sum A over prompt words        share among the words (no start, end or padding)
  contEOT   A_tgt / sum A over words + end token
  pm        base with each module min-maxed before the mean
  pm-noSOT  noSOT with per-module min-max
  sqrt      base ** 0.5 ; rank: base replaced by its rank (uniform)
  gen only: early / mid / late third of the generation steps (base)
usage: lab10.py real|gen shard nshard"""
import sys, math, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
DEV = "cuda"; OUT = Path("/home/shafa/sg_comp/tmp/r63"); GEN = Path(__import__("os").environ.get("D162_WORK", "/home/shafa/sg_comp/jc_eval43/d162"))


def mmt(x, dim=-1):
    lo, hi = x.min(dim, keepdim=True).values, x.max(dim, keepdim=True).values
    return (x - lo) / (hi - lo).clamp_min(1e-12)


def up64(t):
    side = math.isqrt(t.shape[-1]); return F.interpolate(t.reshape(-1, 1, side, side), size=(64, 64), mode="bilinear", align_corners=False).reshape(t.shape[0], -1)


def seeds(CA, gate, ids, tg, extra=None):
    """CA {m: [N, 77]} ; gate {m: [N]} -> {name: [4096]}"""
    ids = list(ids); eot = ids.index(49407); words = [i for i in range(1, eot)]
    acc = {k: 0 for k in ("base", "noSOT", "content", "contEOT", "pm", "pm-noSOT")}
    for m, A in CA.items():
        A = A.float(); g = gate[m].float(); at = A[:, tg].sum(-1)
        r = {"base": at, "noSOT": at / (1 - A[:, 0]).clamp_min(1e-6), "content": at / A[:, words].sum(-1).clamp_min(1e-9),
             "contEOT": at / A[:, words + [eot]].sum(-1).clamp_min(1e-9)}
        for k, v in r.items():
            acc[k] = acc[k] + up64((v * g)[None])[0]
        acc["pm"] = acc["pm"] + mmt(up64((at * g)[None])[0]); acc["pm-noSOT"] = acc["pm-noSOT"] + mmt(up64((r["noSOT"] * g)[None])[0])
    S = {k: mmt(v) for k, v in acc.items()}
    S["sqrt"] = S["base"].sqrt(); S["rank"] = mmt(S["base"].argsort().argsort().float())
    if extra: S.update(extra)
    return S


def graph(pairs, tau=0.6):
    G = 0
    for q, k in pairs:
        q, k = q.to(DEV).float(), k.to(DEV).float(); G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
    return G / len(pairs)


def walk(G, S, a=0.9, nit=60):      # S [B, 4096] -> [B, 4096]
    x = S.T[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, nit + 1):
        x = torch.bmm(G, x); r += (a ** n) * x
    return r.mean(0).T


def reseed(G, S, rounds=2):
    r = mmt(walk(G, S))
    for _ in range(rounds):
        r = mmt(walk(G, torch.maximum(S, (r >= 0.55).float())))
    return r


def v0(Hs, S):                       # Hs: list of head-wise tau-1 graphs, one per call; mean over calls of H H s
    out = 0
    for H in Hs:
        x = S.T[None].expand(H.shape[0], -1, -1).contiguous(); x = torch.bmm(H, torch.bmm(H, x)); out = out + x.mean(0).T
    return out / len(Hs)


def main(domain, shard, nshard):
    res = {}
    with torch.no_grad():
        if domain == "real":
            from lab59_lib import load_dev, item, graph as rgraph
            X = load_dev()[shard::nshard]
            for n, x in enumerate(X):
                it = item(x); d = it.d
                S = seeds({m: d["ca77"][m] for m in it.order}, {m: d["ga"][m] for m in it.order}, d["ids"], list(it.tg))
                ref = it.seed().reshape(-1).float(); S["chk"] = ref
                names = list(S); B = torch.stack([S[k].to(DEV).float() for k in names])
                G = rgraph(it, tau=0.6); P = {"seed": B, "D1": walk(G, B), "R2": reseed(G, B)}; del G
                H = it.H(64, 1.0); x0 = B.T[None].expand(H.shape[0], -1, -1).contiguous(); P["V0"] = torch.bmm(H, torch.bmm(H, x0)).mean(0).T
                res[x["id"]] = {"key": x["id"], **{f"{k}|{p}": [int(c) for c in it.counts(P[p][i].reshape(64, 64))] for i, k in enumerate(names) for p in P}}
                res[x["id"]]["chkdiff"] = float((mmt(ref) - mmt(S["base"].to(DEV))).abs().max())
                del it; torch.cuda.empty_cache()
                if n % 50 == 0: print(domain, n, res[x["id"]]["chkdiff"], flush=True)
        else:
            fs = [f for ds in ("voc", "coco") for f in sorted((GEN / ds).glob("*.npz")) if ".tmp" not in f.name][shard::nshard]
            for n, f in enumerate(fs):
                z = np.load(f); mods = [str(m) for m in z["mods"]]; ns = int(z["nsteps"])
                CAw = {m: torch.from_numpy(z[f"ca|{m}"]).to(DEV).float() for m in mods}; gate = {m: torch.from_numpy(z[f"gate|{m}"]).to(DEV) for m in mods}
                tg = [int(t) for t in z["tg"]]; ids = z["ids"]
                extra = {}
                for w, nm in enumerate(("early", "mid", "late")):
                    extra[nm] = seeds({m: CAw[m][w] for m in mods}, gate, ids, tg)["base"]
                S = seeds({m: CAw[m].sum(0) for m in mods}, gate, ids, tg, extra)
                ref = torch.from_numpy(z["seed"]).to(DEV).reshape(-1).float(); S["chk"] = ref
                names = list(S); B = torch.stack([S[k] for k in names])
                pairs = [(torch.from_numpy(z["q"][i]), torch.from_numpy(z["k"][i])) for i in range(33)]
                G = graph(pairs); P = {"seed": B, "D1": walk(G, B), "R2": reseed(G, B)}; del G
                Hs = [graph([pairs[i]], tau=1.0) for i in range(22, 33)]; P["V0"] = v0(Hs, B); del Hs
                t = torch.from_numpy(z["truth"]).to(DEV); r = {"key": [f.parent.name, str(z["cls"])]}
                for p in P:
                    for i, k in enumerate(names):
                        u = F.interpolate(mmt(P[p][i]).reshape(1, 1, 64, 64), size=t.shape, mode="bilinear", align_corners=False)[0, 0] >= 0.55
                        r[f"{k}|{p}"] = [int((u & t).sum()), int((u | t).sum())]
                r["chkdiff"] = float((mmt(ref) - mmt(S["base"])).abs().max()); r["v0diff"] = float((mmt(P["V0"][names.index("chk")]) - mmt(torch.from_numpy(z["V0"]).to(DEV).reshape(-1))).abs().max())
                res[f.stem] = r; torch.cuda.empty_cache()
                if n % 10 == 0: print(domain, n, r["chkdiff"], r["v0diff"], flush=True)
    (OUT / f"lab10_{domain}_{shard}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
