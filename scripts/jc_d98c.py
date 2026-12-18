import sys, numpy as np
sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
import jc_score44 as S44
from jc_ladder70 import Set
from pathlib import Path
THRG = [round(float(v), 3) for v in S44.THR]
for dom, s in (("real","voc"),("real","context"),("real","coco"),("gen","voc"),("gen","coco")):
    d = Path(f"/home/shafa/sg_comp/jc_sd98/eval/scores_{dom}_{s}"); d15 = Path(f"/home/shafa/sg_comp/jc_sd94/sd15/eval/scores_{dom}_{s}")
    V = {k: [] for k in ("W|seed|raw","A|seed|raw","W|R2|g","sd15seed","sd15R2")}; best = {k: [] for k in ("W","A","sd15")}; cls=[]; grp=[]
    for f in sorted(d.glob("*.npz")):
        g = d15 / f.name
        if ".tmp" in f.name or not g.exists(): continue
        z, z15 = np.load(f), np.load(g); cls.append(str(z["cls"])); grp.append(str(z["img"]))
        for k in ("W|seed|raw","A|seed|raw","W|R2|g"): V[k].append(z[k])
        V["sd15seed"].append(z15["new-n|seed|raw"]); V["sd15R2"].append(z15["new-n|R2|g"])
    St = Set(np.array(cls), np.array(grp), 10, seed=0); i = THRG.index(0.55)
    A = {k: np.stack(v) for k, v in V.items()}
    row = lambda k: f"{St.miou(A[k][:, i]):.3f} (best thr {max(St.miou(A[k][:, j]) for j in range(len(THRG))):.3f})"
    print(dom, s, "| SD3.5 W seed", row("W|seed|raw"), "| SD3.5 A seed", row("A|seed|raw"), "| SD1.5 seed", row("sd15seed"), "| SD1.5 R2", row("sd15R2"))
