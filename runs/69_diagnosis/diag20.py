"""Run 69 diag 20 (exploratory): where paper 2's method (R2g) loses, on run 59's real dev photos and run 63's generated
H1 lab subset. Per item, at full resolution:
  counts tp, fp, fn; fp on other annotated objects (real only)
  boundary band: errors within one attention cell (short side / 64 pixels) of the true boundary vs farther
  AUROC of the R2g map and of the seed (ranking quality, threshold-free)
  best IoU over thresholds 0.05..0.95 (descriptive: how much is the cut vs the ranking)"""
import sys, json, os; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore")
import numpy as np, torch
from scipy.ndimage import distance_transform_edt as edt
from lib65 import items, reseed, full, mmt
from lab13 import gf
OUT = "/home/shafa/sg_comp/tmp/r69"; os.makedirs(OUT, exist_ok=True)


def auroc(score, pos, valid):
    s = score[valid]; p = pos[valid]
    if p.all() or (~p).all(): return float("nan")
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    n1 = p.sum(); n0 = len(p) - n1
    return float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main(dom, shard, nshard):
    res = {}
    with torch.no_grad():
        for n, o in enumerate(items(dom, shard, nshard)):
            sh = o.t.shape; R = gf(full(reseed(o.G, o.s), sh), o.img, 0.02, 1e-3).cpu().numpy(); S = full(o.s, sh).cpu().numpy()
            t, v, ot = o.t.astype(bool), o.valid.astype(bool), o.other.astype(bool); u = R >= 0.55
            cell = min(sh) / 64.0
            d = np.where(t, edt(t), edt(~t))                      # distance to the true boundary (fixed: was min, always 0)
            near = d <= cell
            fp = u & ~t & v; fn = ~u & t & v
            best = max(((u2 := R >= th) & t & v).sum() / max(((u2 | t) & v).sum(), 1) for th in np.arange(0.05, 0.96, 0.05))
            res[o.id] = {"key": o.key, "tp": int((u & t & v).sum()), "fp": int(fp.sum()), "fn": int(fn.sum()),
                         "fp_other": int((fp & ot).sum()), "fp_near": int((fp & near).sum()), "fn_near": int((fn & near).sum()),
                         "area": float(t[v].mean()), "auc": auroc(R, t, v), "auc_seed": auroc(S, t, v), "best": float(best)}
            if n % 40 == 0: print(dom, shard, n, flush=True)
    json.dump(res, open(f"{OUT}/diag20_{dom}_{shard}.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
