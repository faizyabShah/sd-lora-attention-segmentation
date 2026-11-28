"""Lab 11 (dev): M is more precise but under-fills large objects. Combinations to restore recall; threshold sweep of M."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab54_lib import *
X = load_set("dev"); TH = (0.45, 0.5, 0.55, 0.6); BT = {t: Board(X) for t in TH}; B = Board(X)
U = ["up_blocks.3.attentions.%d.transformer_blocks.0.attn1" % i for i in range(3)]
def G(it, tau):
    out = 0
    for m in U:
        q, k = (t.float() for t in it.d["pair"][m]); out = out + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
    return out / 3
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); s = it.seed(); H6, H1 = G(it, 0.6), G(it, 1.0); add = lambda k, m: B.add(k, x["id"], it.counts(m))
        Mm = it.rwr(s, H=H6, a=0.9); v0 = it.V0(s)
        y = s.reshape(1, -1, 1).expand(8, -1, 1)
        for _ in range(4): y = torch.bmm(H1, y)
        f4 = y.squeeze(-1).mean(0)
        add("V0", v0); add("M", Mm); add("V0x4 mean graph", f4)
        add("avg(M, V0)", mmt(Mm) + mmt(v0)); add("avg(M, V0x4mg)", mmt(Mm) + mmt(f4))
        add("max(M, V0)", torch.maximum(mmt(Mm), mmt(v0)))
        add("M on seed^.7", it.rwr(s ** 0.7, H=H6, a=0.9))
        add("M t.7 a.9", it.rwr(s, H=G(it, 0.7), a=0.9))
        # restart on M's own map: second walk seeded by mmt(M) (smooth, not binary)
        add("M then M", it.rwr(mmt(Mm), H=H6, a=0.9))
        add("M then V0 step", torch.bmm(H1, mmt(Mm).reshape(1, -1, 1).expand(8, -1, 1)).squeeze(-1).mean(0))
        for t in TH:
            BT[t].add("M", x["id"], it.counts(Mm, t)); BT[t].add("V0", x["id"], it.counts(v0, t))
        del it, H6, H1
show(B, list(B.r))
for t in TH: print(t, "M", round(BT[t].miou("M"), 3), "V0", round(BT[t].miou("V0"), 3))
