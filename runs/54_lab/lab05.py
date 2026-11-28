"""Lab 05 (dev): flatten the hotspot. (a) seed power gamma < 1; (b) re-seed from the map's own 0.55 mask (x gate, x seed^g),
propagate again; 1-2 rounds. V0 and RWR propagation."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab54_lib import *
X = load_set("dev"); B = Board(X)
def gate64(it):
    g = it.d["ga"]
    return None if g is None else mmt(sum(up64(g[m].float()) for m in it.order))
P = {"V0": lambda it, s: it.V0(s), "RWR": lambda it, s: it.rwr(s)}
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); s = it.seed(); g = gate64(it)
        for pn, pf in P.items():
            m = pf(it, s); B.add(pn, x["id"], it.counts(m))
            for gm in (0.3, 0.5, 0.7):
                B.add(f"{pn} seed^{gm}", x["id"], it.counts(pf(it, s ** gm)))
            for kind in ("mask", "mask*gate", "mask*s^.5"):
                cur = m
                for r in (1, 2):
                    u = (mmt(cur) >= 0.55).float()
                    sd = u if kind == "mask" else u * (g if g is not None else 1) if kind == "mask*gate" else u * s ** 0.5
                    cur = pf(it, sd)
                    B.add(f"{pn} reseed {kind} r{r}", x["id"], it.counts(cur))
                    B.add(f"{pn} reseed {kind} r{r} +orig", x["id"], it.counts(mmt(cur) + mmt(m)))
        del it
show(B, list(B.r))
