"""ours x iSeg on voc100. Task 1 = paper (class given, present >= 1%, binary, class-macro); Task 2 = 21-class standard mIoU.
Presence sources: all / oracle / itag (iSeg's TagCLIP labels) / clip / joint / both (clip & joint) / itag&clip etc.
Map sources: ours (NEGATE maps, thr 0.55, argmax) / iseg (its fam + cam_to_label-style bg threshold) / fusions."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
import voc_score as V
import os
_C = os.environ.get("VOCSET", "dev") == "conf"
D = Path("/home/shafa/sg_comp/tmp/cs/voc100" + ("c" if _C else "")); IS = Path("/home/shafa/sg_comp/tmp/cs/" + ("icc" if _C else "ic") + "/jc_real44/iseg")
data = V.load(D, "ours")


def isg(mode, iid):
    z = np.load(IS / f"voc_{mode}/{iid}.npz"); return z["label"], z["cls_ids"], z["fam"].astype(np.float32)


def t1_from_labels(labs):
    I = {}
    for (iid, M, gt, ft), L in zip(data, labs):
        v = gt != 255
        for k in range(20):
            t = gt == k + 1
            if t.mean() < 0.01:
                continue
            p = (L == k + 1) & v; I.setdefault(k, []).append((p & t).sum() / max((p | t).sum(), 1))
    return 100 * np.mean([np.mean(x) for x in I.values()])


def t2(labs):
    I = np.zeros(21); U = np.zeros(21)
    for (iid, M, gt, ft), L in zip(data, labs):
        v = gt != 255
        for c in range(21):
            p = (L == c) & v; t = gt == c; I[c] += (p & t).sum(); U[c] += (p | t).sum()
    return 100 * np.mean(I / np.maximum(U, 1))


def keepset(src, iid, M, gt, ft):
    if src == "all": return list(range(20))
    if src == "oracle": return [k for k in range(20) if (gt == k + 1).any()]
    if src == "itag": return sorted(int(i) for i in isg("tag", iid)[1])
    if src == "clip": return V.presence(ft, M, "clip", 0.9)
    if src == "joint": return V.presence(ft, M, "joint", 0.5)
    if src == "both": return sorted(set(V.presence(ft, M, "clip", 0.7)) & set(V.presence(ft, M, "joint", 0.5)))
    if src == "itag&both": return sorted(set(keepset("itag", iid, M, gt, ft)) & set(keepset("both", iid, M, gt, ft)))
    if src == "itag|both": return sorted(set(keepset("itag", iid, M, gt, ft)) | set(keepset("both", iid, M, gt, ft)))
    if src == "itag&clip": return sorted(set(keepset("itag", iid, M, gt, ft)) & set(V.presence(ft, M, "clip", 0.5)))
    if src.startswith("vote"):                                       # vote<k>: kept by >= k of itag, clip(0.9), joint(0.5), clip(0.5)
        k_ = int(src[4]); sets = [set(keepset("itag", iid, M, gt, ft)), set(V.presence(ft, M, "clip", 0.9)), set(V.presence(ft, M, "joint", 0.5))]
        if len(src) > 5: sets.append(set(V.presence(ft, M, "clip", 0.5)))
        return [c for c in range(20) if sum(c in s_ for s_ in sets) >= k_]
    raise ValueError(src)


if __name__ == "__main__":
    z = np.load(IS / f"voc_tag/{data[0][0]}.npz"); print("iseg fam shape", z["fam"].shape, "labels", np.unique(z["label"])[:5])
    for mode in ("tag", "given"):
        labs = [isg(mode, iid)[0] for iid, *_ in data]
        print(f"iSeg as released ({mode}): Task 1 {t1_from_labels(labs):.1f} | Task 2 {t2(labs):.1f}")
    for src in sys.argv[1].split(","):
        for thr in (0.55, 0.65):
            labs = [V.assign(M, keepset(src, iid, M, gt, ft), "argmax", thr) for iid, M, gt, ft in data]
            print(f"ours maps, keep={src:10s} thr {thr}: Task 2 {t2(labs):.1f}")


FAMSRC = None


def famsrc(src):
    return FAMSRC or ("given" if src == "oracle" else "tag")


def fuse_run(src, alpha, how, thr, bgmode="const"):
    labs = []
    for iid, M, gt, ft in data:
        keep = keepset(src, iid, M, gt, ft); L = np.zeros(M.shape[1:], np.uint8)
        if keep:
            fam = isg(famsrc(src), iid)[2]
            Fm = fam[keep] / np.maximum(fam[keep].reshape(len(keep), -1).max(1), 1e-6)[:, None, None]
            Om = M[keep]
            X = alpha * Om + (1 - alpha) * Fm if how == "sum" else (Om ** alpha) * (Fm ** (1 - alpha))
            am = X.argmax(0); mx = X.max(0)
            for j, k in enumerate(keep):
                L[(am == j) & (mx >= thr)] = k + 1
        labs.append(L)
    return labs


def fam_stats():
    v = [isg("tag", iid)[2] for iid, *_ in data[:5]]; print("fam max", [float(x.max()) for x in v], "min", [float(x.min()) for x in v])


def fuse_prune(src, alpha, how, thr, minfrac):
    labs = []
    for iid, M, gt, ft in data:
        keep = keepset(src, iid, M, gt, ft); L = np.zeros(M.shape[1:], np.uint8)
        fam = isg(famsrc(src), iid)[2]
        for _ in range(3):
            L = np.zeros(M.shape[1:], np.uint8)
            if not keep:
                break
            Fm = fam[keep] / np.maximum(fam[keep].reshape(len(keep), -1).max(1), 1e-6)[:, None, None]; Om = M[keep]
            X = alpha * Om + (1 - alpha) * Fm if how == "sum" else (Om ** alpha) * (Fm ** (1 - alpha))
            am = X.argmax(0); mx = X.max(0)
            for j, k in enumerate(keep):
                L[(am == j) & (mx >= thr)] = k + 1
            frac = {k: (L == k + 1).mean() for k in keep}; nk = [k for k in keep if frac[k] >= minfrac]
            if nk == keep:
                break
            keep = nk
        labs.append(L)
    return labs
