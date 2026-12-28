# backbones table: SD 2.1 (run 94 new) and SDXL (run 107 new), thr 0.55, guided; gain CIs, photo bootstrap 2000
import os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
import jc_score44 as S44
from jc_ladder70 import Set
from jc_real44 import VOC20
THRG = [round(float(v), 3) for v in S44.THR]; ti = THRG.index(0.55)
src = {"sd21": Path(os.environ.get("BB_SD21", "/home/shafa/sg_comp/jc_sd119/sd21/eval")), "sdxl": Path(os.environ.get("BB_XL", "/home/shafa/sg_comp/jc_xl119/eval"))}
for bb, d0 in src.items():
    out = []
    for dom, s, cols in (("real", "voc", ["all"]), ("real", "context", ["all"]), ("real", "coco", ["all", "voc", "oth"]), ("gen", "voc", ["all"]), ("gen", "coco", ["all"])):
        d = d0 / f"scores_{dom}_{s}"; fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name)
        Z = [np.load(f) for f in fs]; cls = np.array([str(z["cls"]) for z in Z]); grp = np.array([str(z["img"]) for z in Z])
        n = np.stack([z["new-n|R2|g"][ti] for z in Z]); g = np.stack([z["new-g|R2|g"][ti] for z in Z])
        for c in cols:
            m = np.ones(len(Z), bool) if c == "all" else (np.isin(cls, list(VOC20)) if c == "voc" else ~np.isin(cls, list(VOC20)))
            S = Set(cls[m], grp[m], 2000, seed=0); bd = S.boot(g[m]) - S.boot(n[m])
            out.append(f"{dom}-{s}-{c} n={m.sum()} {100*S.miou(n[m]):.1f} -> {100*S.miou(g[m]):.1f} ({100*(S.miou(g[m])-S.miou(n[m])):+.1f} [{100*np.nanpercentile(bd,2.5):+.1f},{100*np.nanpercentile(bd,97.5):+.1f}])")
    print(bb); print("\n".join(out), flush=True)
