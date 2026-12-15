"""Descriptive: SD 1.5 NEGATE new (run 94) vs old (paper) vs NERVE on all five test sets, same items, paired bootstrap."""
import sys, glob; sys.path[:0] = ['scripts', '.']
import numpy as np
from pathlib import Path
import jc_eval43 as E, jc_score44 as S44
from jc_real44 import WORK as W44, VOC20
from jc_ladder70 import Set
import jc_sd93 as S93
THRG = [round(float(v), 3) for v in S44.THR]; i55 = THRG.index(0.55)
D30, H30 = S93.split30()
EV = Path('/home/shafa/sg_comp/jc_sd94/sd15/eval')
out = []
for dom, s, nm in (("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
                   ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")):
    fs = sorted(f for f in (EV / f"scores_{dom}_{s}").glob("*.npz") if ".tmp" not in f.name)
    cls, grp, new, old, ner = [], [], [], [], []
    nchk = 0
    for f in fs:
        z = np.load(f)
        if dom == "real":
            b = W44 / f"scores_{s}" / f.name
            if not b.exists(): continue
            nb = np.load(b)["nerve|own"]
        else:
            b = E.WORK / f"{s}_scores" / f.name
            if not b.exists(): continue
            nb = np.load(b)["nerve|own"]
            if nchk < 20:      # same generated image and truth as run 43?
                cap = np.load(EV / f"cap_gen_{s}" / f.name); r43 = np.load(E.WORK / s / f.name)
                assert np.array_equal(cap["truth"].astype(bool), r43["truth"].astype(bool)), f.name; nchk += 1
        cls.append(str(z["cls"])); grp.append(str(z["img"])); new.append(z["new-g|R2|g"][i55]); old.append(z["old-g|R2|g"][i55]); ner.append(nb)
    cls, grp = np.array(cls), np.array(grp); V = {"new": np.stack(new), "old": np.stack(old), "nerve": np.stack(ner)}
    subs = [(nm, np.ones(len(cls), bool))]
    if nm in ("PASCAL Context", "COCO-Object"):
        subs += [(f"{nm}: 20 VOC classes", np.isin(cls, VOC20)), (f"{nm}: other classes", ~np.isin(cls, VOC20))]
    if nm == "COCO-Object":
        subs += [(f"{nm}: 30 held-out classes", np.isin(cls, H30))]
    for lab, sel in subs:
        S = Set(cls[sel], grp[sel], 2000, seed=94); m = {k: S.miou(v[sel]) for k, v in V.items()}; bt = {k: S.boot(v[sel]) for k, v in V.items()}
        ci = lambda a, b: f"{m[a]-m[b]:+.3f} [{np.nanpercentile(bt[a]-bt[b],2.5):+.3f}, {np.nanpercentile(bt[a]-bt[b],97.5):+.3f}]"
        out.append(f"| {lab} ({int(sel.sum())}/{len(fs)}) | {m['new']:.3f} | {m['old']:.3f} | {m['nerve']:.3f} | {ci('new','old')} | {ci('new','nerve')} | {ci('old','nerve')} |")
print("| Set (items with NERVE / all) | NEGATE new | NEGATE before | NERVE | new − before | new − NERVE | before − NERVE |")
print("|---|---:|---:|---:|---|---|---|"); print("\n".join(out))
