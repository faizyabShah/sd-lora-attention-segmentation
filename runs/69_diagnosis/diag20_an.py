"""Summarise diag 20 per domain / column / size: pixel error shares and item failure types."""
import json, glob, sys
import numpy as np
SMALL = 0.05
for dom in ("real", "gen"):
    R = {}
    for f in glob.glob(f"/home/shafa/sg_comp/tmp/r69/diag20_{dom}_*.json"): R.update(json.load(open(f)))
    if not R: continue
    def grp(i, r):
        if dom == "real": return i.split("_")[0].replace("ctx", "context")
        return "VOC-Sim" if r["key"][0] == "voc" else "COCO-Cap"
    G = {}
    for i, r in R.items():
        for g in ("all", grp(i, r), "small" if r["area"] < SMALL else "not small"): G.setdefault(g, []).append(r)
    print(f"\n== {dom}: {len(R)} items")
    print(f"{'group':10s} {'n':>4s} {'IoU':>5s} {'best':>5s} {'P':>5s} {'R':>5s} {'AUC':>5s} {'AUCs':>5s} | {'FP oth':>6s} {'FP nr':>6s} {'FN nr':>6s} | {'fail':>5s} {'wrongobj':>8s} {'under':>5s} {'spill':>5s} {'edge':>5s}")
    for g, L in G.items():
        tp = np.array([r["tp"] for r in L], float); fp = np.array([r["fp"] for r in L], float); fn = np.array([r["fn"] for r in L], float)
        iou = tp / np.maximum(tp + fp + fn, 1); P = tp / np.maximum(tp + fp, 1); Rc = tp / np.maximum(tp + fn, 1)
        fo = sum(r["fp_other"] for r in L) / max(fp.sum(), 1); fpn = sum(r["fp_near"] for r in L) / max(fp.sum(), 1); fnn = sum(r["fn_near"] for r in L) / max(fn.sum(), 1)
        err = fp + fn; near = np.array([r["fp_near"] + r["fn_near"] for r in L])
        fail = iou < 0.5
        wo = fail & (np.array([r["fp_other"] for r in L]) > 0.5 * err) if dom == "real" else np.zeros_like(fail)
        under = fail & (P >= 0.8) & (Rc < 0.6); spill = fail & (P < 0.5) & ~wo; edge = fail & (near > 0.5 * err)
        print(f"{g:10s} {len(L):4d} {iou.mean():.3f} {np.mean([r['best'] for r in L]):.3f} {P.mean():.3f} {Rc.mean():.3f} "
              f"{np.nanmean([r['auc'] for r in L]):.3f} {np.nanmean([r['auc_seed'] for r in L]):.3f} | {fo:6.2f} {fpn:6.2f} {fnn:6.2f} | "
              f"{fail.mean():5.2f} {wo.mean():8.2f} {under.mean():5.2f} {spill.mean():5.2f} {edge.mean():5.2f}")
print("\nIoU = item mean (not class-macro); best = best fixed-per-item threshold (descriptive); AUC/AUCs = ranking of R2g / seed;"
      "\nFP oth = share of FP pixels on other annotated objects; FP nr / FN nr = share within one attention cell of the true boundary;"
      "\nfail = items IoU < 0.5; wrongobj = failed with > half the errors on other objects; under = failed, P >= 0.8, R < 0.6;"
      "\nspill = failed, P < 0.5 (not wrong-object); edge = failed with > half the errors within one cell of the boundary.")
