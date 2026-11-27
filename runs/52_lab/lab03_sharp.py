"""Lab 03 (dev): our own sharp propagation to pair with V0 (instead of iSeg's ERS)."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import torch
from lab52_lib import Item, Board, load_set, mmt

X = load_set("dev"); B = Board(X)


def Htau(it, P, tau):
    q, k = it.d[P]["qk"][64]; q, k = q.float(), k.float()
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)


def prop(H, v, steps, floor=None):
    x = v[None].expand(H.shape[0], -1).contiguous()
    for _ in range(steps):
        x = torch.bmm(H, x.unsqueeze(-1)).squeeze(-1)
        if floor is not None:                             # remove each head's floor (its q-quantile), keep the rest
            x = (x - torch.quantile(x, floor, dim=1, keepdim=True)).clamp_min(0)
    return mmt(x.mean(0))


def variants(it, P):
    s = it.seed(P, True); H = it.H(P); v0 = prop(H, s, 2); ers = mmt(it.ers(P, s)); out = {"V0": v0, "avg(V0,ERS)": (v0 + ers) / 2}
    for tau in (0.5, 0.7):
        Ht = Htau(it, P, tau); vt = prop(Ht, s, 2); out[f"Vt{tau}"] = vt; out[f"avg(V0,Vt{tau})"] = (v0 + vt) / 2
        vt5 = prop(Ht, s, 5); out[f"avg(V0,Vt{tau}x5)"] = (v0 + vt5) / 2
        del Ht
    for fl in (0.5, 0.8):
        vf = prop(H, s, 2, fl); out[f"Vfl{fl}"] = vf; out[f"avg(V0,Vfl{fl})"] = (v0 + vf) / 2
        vf5 = prop(H, s, 5, fl); out[f"avg(V0,Vfl{fl}x5)"] = (v0 + vf5) / 2
    v1 = prop(H, s, 1); out["avg(V0,V1)"] = (v0 + v1) / 2; out["avg(V0,seed)"] = (v0 + s) / 2
    out["avg(V1..V4)"] = sum(prop(H, s, n) for n in (1, 2, 3, 4)) / 4
    return out


with torch.no_grad():
    for x in X:
        it = Item(x, "dev")
        for P in ("T", "F"):
            for k, m in variants(it, P).items():
                B.add(f"{P}|{k}", x["id"], it.score(m))
        del it; torch.cuda.empty_cache()
for k in sorted(B.r, key=lambda k: -B.miou(k)):
    print(B.line(k, "T|V0"))
