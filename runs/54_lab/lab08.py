"""Lab 08 (dev): refine the multi-layer decoder graph: layer sets x temperature x restart; V0 steps on the mean graph."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab54_lib import *
X = load_set("dev"); B = Board(X)
U = {"0": "up_blocks.3.attentions.0", "1": "up_blocks.3.attentions.1", "2": "up_blocks.3.attentions.2"}
nm = lambda m: m + ".transformer_blocks.0.attn1"
SETS = ["1", "2", "01", "12", "02", "012"]
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); s = it.seed(); add = lambda k, m: B.add(k, x["id"], it.counts(m))
        add("V0", it.V0(s)); add("RWR", it.rwr(s))
        L = {k: it.logits(64) if k == "2" else None for k in U}
        for k in U:
            if L[k] is None:
                q, kk = (t.float() for t in it.d["pair"][nm(U[k])]); L[k] = torch.bmm(q, kk.transpose(1, 2)) / math.sqrt(q.shape[-1])
        for tau in (0.5, 0.6, 0.8, 1.0):
            Hk = {k: torch.softmax(L[k] / tau, -1) for k in U}
            for S in SETS:
                H = sum(Hk[k] for k in S) / len(S)
                for a in (0.8, 0.9, 0.95):
                    if S in ("1", "2") and a != 0.9: continue
                    add(f"RWR {S} t{tau} a{a}", it.rwr(s, H=H, a=a))
                if tau == 1.0:
                    x0 = s.reshape(1, -1, 1).expand(8, -1, 1)
                    for st in (1, 2, 3, 4):
                        y = x0
                        for _ in range(st): y = torch.bmm(H, y)
                        add(f"V0x{st} {S}", y.squeeze(-1).mean(0))
            del Hk
        del it, L
show(B, sorted(B.r, key=lambda k: -B.miou(k))[:40])
