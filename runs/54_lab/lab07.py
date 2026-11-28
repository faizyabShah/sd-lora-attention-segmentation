"""Lab 07 (dev): which self-attention graph to walk on: each 64 x 64 attn1 module, their mean, alternating layers, and a
coarse 16 x 16 semantic walk combined with the fine walk."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch, torch.nn.functional as F
from lab54_lib import *
X = load_set("dev"); B = Board(X)
M64 = ["down_blocks.0.attentions.0", "down_blocks.0.attentions.1", "up_blocks.3.attentions.0", "up_blocks.3.attentions.1", "up_blocks.3.attentions.2"]
M16 = ["down_blocks.2.attentions.0", "down_blocks.2.attentions.1", "up_blocks.1.attentions.0", "up_blocks.1.attentions.1", "up_blocks.1.attentions.2"]
nm = lambda m: m + ".transformer_blocks.0.attn1"
def Hof(it, m, tau):
    q, k = (t.float() for t in it.d["pair"][nm(m)])
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
def down(s, r):
    return F.adaptive_avg_pool2d(s.reshape(1, 1, 64, 64), r).reshape(-1)
def up(v, r):
    return F.interpolate(v.reshape(1, 1, r, r), size=(64, 64), mode="bilinear", align_corners=False).reshape(-1)
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); s = it.seed(); add = lambda k, m: B.add(k, x["id"], it.counts(m))
        v0 = it.V0(s); r0 = it.rwr(s); add("V0", v0); add("RWR", r0)
        for tau in (1.0, 0.6):
            Hs = {m: Hof(it, m, tau) for m in M64}
            for m in M64[:2] + M64[3:4]:
                if tau == 1.0:
                    add(f"V0 on {m[:-13]}", it.V0(s) if m == M64[4] else torch.bmm(Hs[m], torch.bmm(Hs[m], s.reshape(1, -1, 1).expand(8, -1, 1))).squeeze(-1).mean(0))
                else:
                    add(f"RWR on {m[:-13]}", it.rwr(s, H=Hs[m]))
            Hu = sum(Hs[m] for m in M64[2:]) / 3; Ha = sum(Hs.values()) / 5
            if tau == 1.0:
                add("V0 on mean up3", torch.bmm(Hu, torch.bmm(Hu, s.reshape(1, -1, 1).expand(8, -1, 1))).squeeze(-1).mean(0))
                add("V0 on mean all5", torch.bmm(Ha, torch.bmm(Ha, s.reshape(1, -1, 1).expand(8, -1, 1))).squeeze(-1).mean(0))
                add("RWR t1 a.9 on mean up3", it.rwr(s, H=Hu, a=0.9))
            else:
                add("RWR on mean up3", it.rwr(s, H=Hu)); add("RWR on mean all5", it.rwr(s, H=Ha))
                add("RWR a.9 on mean up3", it.rwr(s, H=Hu, a=0.9))
            del Hs, Hu, Ha
        # coarse semantic walk at 16 x 16 (mean of 5 modules), restart walk, then combine with the fine maps
        H16 = sum(Hof(it, m, 1.0) for m in M16) / 5; s16 = down(s, 16)
        c16 = up(mmt(it.rwr(s16, H=H16, a=0.9, nit=30)), 16)
        add("coarse16 alone", c16)
        add("RWR x coarse16", mmt(r0) * c16); add("V0 x coarse16", mmt(v0) * c16)
        add("RWR x sqrt coarse16", mmt(r0) * c16.sqrt()); add("RWR + coarse16", mmt(r0) + c16)
        add("RWR(seed x coarse16)", it.rwr(s * c16))
        del it, H16
show(B, list(B.r))
