"""voc100 scoring. Task 1 (paper): items = (image, class) with class >= 1% of the image, binary mask at 0.55, class-macro IoU.
Task 2 (standard multi-class): one label map per image (0 = background, k+1 = class k), 21-class dataset mIoU (void 255 excluded).
Multi-class rules: which classes are kept (all / oracle GT list / CLIP / joint profile) x how pixels are assigned."""
import argparse, json, sys
from pathlib import Path
import numpy as np


def load(d, arm):
    d = Path(d); out = []
    for f in sorted(d.glob(f"*_{arm}.npz")):
        iid = f.name[:-len(f"_{arm}.npz")]; z = np.load(f); gt = np.load(d / f"{iid}_gt.npz")["gt"]
        ft = dict(np.load(d / f"{iid}_feat.npz")) if (d / f"{iid}_feat.npz").exists() else {}
        if (d / f"{iid}_raw.npz").exists():
            r = np.load(d / f"{iid}_raw.npz"); ft["rn"], ft["rg"] = r["n"], r["g"]
        out.append((iid, z["maps"].astype(np.float32), gt, ft))
    return out


def task1(data, thr=0.55):
    I = {};
    for iid, M, gt, _ in data:
        v = gt != 255
        for k in range(20):
            t = gt == k + 1
            if t.mean() < 0.01:
                continue
            p = (M[k] >= thr) & v; I.setdefault(k, []).append((p & t).sum() / max((p | t).sum(), 1))
    return 100 * np.mean([np.mean(v) for v in I.values()]), len(I)


def presence(ft, M, rule, tau):
    k20 = range(20)
    if rule == "all":
        return list(k20)
    if rule.startswith("both"):                                      # both:<clip tau> with joint at 0.5
        a_ = set(presence(ft, M, "clip", tau)); b_ = set(presence(ft, M, "joint", 0.5)); return sorted(a_ & b_)
    if rule.startswith("either"):
        a_ = set(presence(ft, M, "clip", tau)); b_ = set(presence(ft, M, "joint", 0.7)); return sorted(a_ | b_)
    if rule.startswith("clip"):
        def prob(L):
            if np.isnan(L).all():
                return np.zeros(20)
            e = np.exp(L - np.nanmax(L, 1, keepdims=True)); e = np.nan_to_num(e); return np.array([e[k, k] / max(e[k].sum(), 1e-12) for k in k20])
        p = np.maximum(prob(ft["clip_fill"]), prob(ft["clip_patch"])); return [k for k in k20 if p[k] >= tau]
    if rule in ("ret", "retrel", "gpeak", "gsum"):                  # gate-based presence from raw seeds (ft = raw npz)
        n, g = ft["rn"], ft["rg"]
        if rule in ("ret", "retrel"):
            r = g.reshape(20, -1).sum(1) / np.maximum(n.reshape(20, -1).sum(1), 1e-12)
            if rule == "retrel":
                r = r / r.max()
        elif rule == "gpeak":
            r = g.reshape(20, -1).max(1); r = r / r.max()
        else:
            r = g.reshape(20, -1).sum(1); r = r / r.max()
        return [k for k in k20 if r[k] >= tau]
    if rule.startswith("joint"):                                     # class must win profile competition on >= tau of its mask
        import torch, torch.nn.functional as F
        S = ft["S"].astype(np.float32); keep = []
        for k in k20:
            m = M[k] >= 0.55
            if not m.any():
                continue
            win = (S[k].argmax(0) == k).astype(np.float32)
            W = F.interpolate(torch.from_numpy(win)[None, None], size=M.shape[1:], mode="nearest")[0, 0].numpy() > 0.5
            if (W & m).sum() / m.sum() >= tau:
                keep.append(k)
        return keep
    raise ValueError(rule)


def assign(M, keep, how, thr):
    L = np.zeros(M.shape[1:], np.uint8)
    if not keep:
        return L
    Mk = M[keep]
    if how == "argmax":
        am = Mk.argmax(0); mx = Mk.max(0)
        for j, k in enumerate(keep):
            L[(am == j) & (mx >= thr)] = k + 1
    elif how == "small":                                             # smallest mask on top
        for k in sorted(keep, key=lambda k: -(M[k] >= thr).sum()):
            L[M[k] >= thr] = k + 1
    return L


def task2(data, rule, tau, how, thr):
    I = np.zeros(21); U = np.zeros(21)
    for iid, M, gt, ft in data:
        if rule == "oracle":
            keep = [k for k in range(20) if (gt == k + 1).mean() >= 0.0001 * 0 + 1e-9 and (gt == k + 1).any()]
        else:
            keep = presence(ft, M, rule, tau)
        L = assign(M, keep, how, thr); v = gt != 255
        for c in range(21):
            p = (L == c) & v; t = gt == c; I[c] += (p & t).sum(); U[c] += (p | t).sum()
    ok = U > 0; return 100 * np.mean(I[ok] / U[ok]), 100 * I[0] / U[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--arm", default="ours")
    ap.add_argument("--rules", default="all,oracle"); ap.add_argument("--taus", default="0"); ap.add_argument("--how", default="argmax,small")
    ap.add_argument("--thrs", default="0.55"); a = ap.parse_args(); data = load(a.dir, a.arm)
    m1, nc = task1(data); print(f"{a.arm}: {len(data)} images | TASK 1 (paper, class given): {m1:.1f} over {nc} classes")
    for rule in a.rules.split(","):
        for tau in ([0.0] if rule in ("all", "oracle") else [float(t) for t in a.taus.split(",")]):
            for how in a.how.split(","):
                for thr in [float(t) for t in a.thrs.split(",")]:
                    m2, bg = task2(data, rule, tau, how, thr)
                    print(f"  TASK 2 multi-class  keep={rule:7s} tau={tau:.2f} assign={how:6s} thr={thr:.2f}  mIoU {m2:.1f}  (background IoU {bg:.1f})")
