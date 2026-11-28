"""Lab 12 (dev): test-time augmentation. Extra passes (noise 1, 2; flipped photo at noise 0). Per pass: our gated seed,
walk M (mean of the 3 decoder 64 x 64 layers, t 0.6, a 0.9) or V0; flip back; average the min-maxed maps."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab54_lib import *
X = load_set("dev"); B = Board(X)
U = ["up_blocks.3.attentions.%d.transformer_blocks.0.attn1" % i for i in range(3)]
def graph(pair, tau):
    out = 0
    for m in U:
        q, k = (t.float().to(DEV) for t in pair[m]); out = out + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
    return out / 3
def seed_of(p, order):
    s = 0
    for m in order:
        t = p["ca"][m].float().to(DEV)
        if p["ga"] is not None: t = t * p["ga"][m].float().to(DEV)
        s = s + up64(t)
    return mmt(s)
fl = lambda v: v.reshape(64, 64).flip(1).reshape(-1)
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); A = torch.load(W / "dev/aug" / f"{x['id']}.pt", map_location=DEV, weights_only=False)
        add = lambda k, m: B.add(k, x["id"], it.counts(m))
        s0 = it.seed(); G0 = graph(it.d["pair"], 0.6); M = {"o": mmt(it.rwr(s0, H=G0, a=0.9))}; V = {"o": mmt(it.V0(s0))}; S = {"o": s0}
        for k, p in A.items():
            s = seed_of(p, it.order); G = graph(p["pair"], 0.6); m = mmt(it.rwr(s, H=G, a=0.9))
            q, kk = (t.float().to(DEV) for t in p["pair"][U[2]]); H1 = torch.softmax(torch.bmm(q, kk.transpose(1, 2)) / math.sqrt(q.shape[-1]), -1)
            v = mmt(torch.bmm(H1, torch.bmm(H1, s.reshape(1, -1, 1).expand(8, -1, 1))).squeeze(-1).mean(0))
            if p["flip"]: m, v, s = fl(m), fl(v), fl(s)
            M[k], V[k], S[k] = m, v, s; del G, H1
        add("V0", V["o"]); add("M", M["o"])
        for nm, ks in (("noise3", ("o", "n1", "n2")), ("flip2", ("o", "flip")), ("all4", ("o", "n1", "n2", "flip"))):
            add(f"V0 tta {nm}", sum(V[k] for k in ks)); add(f"M tta {nm}", sum(M[k] for k in ks))
        add("M on tta-seed all4", it.rwr(mmt(sum(S.values())), H=G0, a=0.9))
        add("M n1 alone", M["n1"]); add("M flip alone", M["flip"])
        del it, A, G0
show(B, list(B.r))
