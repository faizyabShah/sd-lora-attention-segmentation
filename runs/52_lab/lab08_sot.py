"""Lab 08 (dev): partial start-token normalisation (T prompt), each through V0 and RWR (t0.6, a0.95)."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import numpy as np, torch
from lab52_lib import Item, Board, load_set, mmt, up64, SMALL

X = load_set("dev"); B = Board(X)


def Htau(it, P, tau):
    q, k = it.d[P]["qk"][64]; q, k = q.float(), k.float()
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)


def rwr(H, s, a=0.95, nit=60):
    x0 = s[None].expand(H.shape[0], -1).contiguous(); y = x0; r = torch.zeros_like(x0)
    for n in range(1, nit + 1):
        y = torch.bmm(H, y.unsqueeze(-1)).squeeze(-1); r += (a ** n) * y
    return mmt(r.mean(0))


def seeds(it, P="T"):
    p = it.d[P]; tg = p["sel"][it.x["cls"]]; eot = max(tg) + 1           # T prompt: the word is last, then EOT
    words = list(range(1, eot))                                         # every word token of the prompt
    out = {}
    def agg(f, gate=True, red="mean"):
        L = []
        for m in p["order"]:
            ca = p["ca"][m].float(); t = f(ca)
            if gate and p["ga"] is not None:
                t = t * p["ga"][m].float()
            L.append(up64(t))
        L = torch.stack(L)
        return mmt(L.mean(0) if red == "mean" else (L.max(0).values if red == "max" else torch.stack([mmt(l) for l in L]).mean(0)))
    tgt = lambda ca: ca[:, tg].mean(-1)
    out["base"] = agg(tgt)
    for b in (0.25, 0.5, 0.75, 1.0):
        out[f"noSOT{b}"] = agg(lambda ca, b=b: ca[:, tg].mean(-1) / (1 - ca[:, 0]).clamp_min(1e-6) ** b)
    out["avg(base,noSOT)"] = (out["base"] + out["noSOT1.0"]) / 2
    return out


with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); H = it.H("T"); Ht = Htau(it, "T", 0.6)
        for nm, s in seeds(it).items():
            B.add(f"{nm}|V0", x["id"], it.score(mmt(torch.bmm(H, torch.bmm(H, s[None].expand(8, -1).unsqueeze(-1))).squeeze(-1).mean(0))))
            B.add(f"{nm}|rwr", x["id"], it.score(rwr(Ht, s)))
            B.add(f"{nm}|rwr.9", x["id"], it.score(rwr(Ht, s, 0.9)))
        del it, H, Ht; torch.cuda.empty_cache()

for k in sorted(B.r, key=lambda k: -B.miou(k)):
    print(B.line(k, "base|V0"))
