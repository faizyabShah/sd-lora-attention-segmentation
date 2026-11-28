"""Lab 16 (development): the DiffEdit-style noise difference |eps(word) - eps("")| as an independent cue.
(a) alone; (b) multiplying the seed or the map; (c) as a referee for each item's threshold."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab54_lib import *
U = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
TS = (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75)
def graph(it, tau):
    out = 0
    for m in U:
        q, k = (t.float() for t in it.d["pair"][m]); out = out + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
    return out / 3
X = [dict(x, set=s) for s in ("dev", "conf") for x in load_set(s)]; B = Board(X)
def referee(m, D, mode):
    m = mmt(m); best, bt = -1, 0.55
    for t in TS:
        u = (m >= t).float()
        if mode == "iou":
            dm = (D >= D.mean()).float(); sc = float((u * dm).sum() / ((u + dm) > 0).float().sum().clamp_min(1))
        else:   # contrast: mean cue inside minus outside
            sc = float(D[u > 0].mean() - D[u == 0].mean()) if 0 < u.sum() < 4096 else -1
        if sc > best: best, bt = sc, t
    return bt
with torch.no_grad():
    for x in X:
        it = Item(x, x["set"]); s = it.seed(); add = lambda k, m, t=0.55: B.add(k, x["id"], it.counts(m, t))
        dd = torch.tensor(np.load(W / x["set"] / "diff" / f"{x['id']}.npz")["d"].astype(np.float32), device=DEV)   # [3 t, 4 noise, 64, 64]
        Dt = {f"t{t}": mmt(dd[i].mean(0)).reshape(-1) for i, t in enumerate((100, 300, 500))}; Dt["tall"] = mmt(sum(Dt.values()))
        v0 = it.V0(s); d1 = it.rwr(s, H=graph(it, 0.6), a=0.9)
        add("V0", v0); add("D1", d1)
        for k, D in Dt.items():
            add(f"diff {k} alone", D)
            add(f"V0 x diff {k}", mmt(v0) * D); add(f"D1 x diff {k}", mmt(d1) * D); add(f"D1 x sqrt diff {k}", mmt(d1) * D.sqrt())
            add(f"V0(seed x diff {k})", it.V0(s * D))
        for k in ("t300", "tall"):
            for mode in ("iou", "contrast"):
                add(f"V0 referee {mode} {k}", v0, referee(v0, Dt[k], mode)); add(f"D1 referee {mode} {k}", d1, referee(d1, Dt[k], mode))
        del it
show(B, list(B.r))
