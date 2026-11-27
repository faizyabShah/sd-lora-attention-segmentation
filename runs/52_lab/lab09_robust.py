"""Lab 09 (dev): neighbourhood of SOT-normalised seed (b 0.5) + RWR; does the gate still matter."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import torch
from lab52_lib import Item, Board, load_set, mmt, up64

X = load_set("dev"); B = Board(X)


def Htau(it, P, tau):
    q, k = it.d[P]["qk"][64]; q, k = q.float(), k.float()
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)


def rwr(H, s, a, nit=60):
    x0 = s[None].expand(H.shape[0], -1).contiguous(); y = x0; r = torch.zeros_like(x0)
    for n in range(1, nit + 1):
        y = torch.bmm(H, y.unsqueeze(-1)).squeeze(-1); r += (a ** n) * y
    return mmt(r.mean(0))


def seed(it, b, gated, P="T"):
    p = it.d[P]; tg = p["sel"][it.x["cls"]]; s = 0
    for m in p["order"]:
        ca = p["ca"][m].float(); t = ca[:, tg].mean(-1) / (1 - ca[:, 0]).clamp_min(1e-6) ** b
        if gated and p["ga"] is not None:
            t = t * p["ga"][m].float()
        s = s + up64(t)
    return mmt(s)


with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); H = it.H("T")
        for gn, gated in (("UL", True), ("U-", False)):
            for b in (0.0, 0.5):
                s = seed(it, b, gated)
                B.add(f"{gn} b{b} V0", x["id"], it.score(mmt(torch.bmm(H, torch.bmm(H, s[None].expand(8, -1).unsqueeze(-1))).squeeze(-1).mean(0))))
        for tau in (0.5, 0.55, 0.6, 0.65, 0.7):
            Ht = Htau(it, "T", tau)
            for gn, gated in (("UL", True), ("U-", False)):
                for b in ((0.0, 0.5) if gn == "U-" else (0.5,)):
                    s = seed(it, b, gated)
                    for a in (0.85, 0.9, 0.95):
                        if gn == "U-" and (tau, a) != (0.6, 0.9):
                            continue
                        B.add(f"{gn} b{b} rwr t{tau} a{a}", x["id"], it.score(rwr(Ht, s, a)))
            del Ht
        del it, H; torch.cuda.empty_cache()

for k in sorted(B.r, key=lambda k: -B.miou(k)):
    print(B.line(k, "UL b0.0 V0"))
