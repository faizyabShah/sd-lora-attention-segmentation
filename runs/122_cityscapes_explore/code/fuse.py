"""Offline: presence score from gate retention, and merge rules for a label map, vs SegFormer pseudo truth."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from seg import CSW, PAL, WCOL
THINGS = ["person", "bicycle", "motorbike", "car", "truck", "bus", "train", "traffic light", "sign"]

def auc(s, y):
    s, y = np.asarray(s), np.asarray(y, bool); o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--thr", type=float, default=0.55)
    ap.add_argument("--tau", default="0,0.2,0.3,0.4,0.5"); ap.add_argument("--rules", default="argmax,things,rawarg,rawmask,rawmask2"); ap.add_argument("--arm", default="ours"); ap.add_argument("--panels", default=""); ap.add_argument("--oracle", type=float, default=0)
    a = ap.parse_args(); d = Path(a.dir); rows = [r for r in json.loads((d / "rows.json").read_text()) if r["arm"] == a.arm]
    R = {(r["img"], r["word"]): r for r in rows}; imgs = sorted({r["img"] for r in rows})
    # presence
    y = [r["area"] >= 0.01 for r in rows]
    for nm, f in (("retention gmean/nmean", lambda r: r["gmean"] / max(r["nmean"], 1e-12)), ("gated max", lambda r: r["gmax"]),
                  ("ungated max", lambda r: r["nmax"]), ("gated mean", lambda r: r["gmean"]), ("listed in prompt", lambda r: float(r.get("listed", 0)))):
        print(f"presence AUC {nm:24s} {auc([f(r) for r in rows], y):.3f}  (present {sum(y)}/{len(y)})")
    words = list(CSW); idx = {w: i for i, w in enumerate(words)}
    def truth(lab):
        t = np.full(lab.shape, 255, np.uint8)
        for w, ids in CSW.items():
            t[np.isin(lab, ids)] = idx[w]
        return t
    def miou(pairs):
        I = np.zeros(len(words)); U = np.zeros(len(words))
        for p, t in pairs:
            v = t != 255
            for k in range(len(words)):
                pk, tk = (p == k) & v, (t == k)
                I[k] += (pk & tk).sum(); U[k] += (pk | tk).sum()
        ok = U > 0; pc = {words[k]: I[k] / U[k] for k in range(len(words)) if ok[k]}
        return 100 * np.mean(list(pc.values())), pc
    def merge(img, rule, tau, listed_only=False):
        z = np.load(d / f"{Path(img).stem}_{a.arm}.npz"); ws = [str(w) for w in z["words"]]; M = z["maps"].astype(np.float32)
        ret = np.array([R[(img, w)]["gmean"] / max(R[(img, w)]["nmean"], 1e-12) for w in ws]); rel = ret / ret.max()
        keep = [i for i, w in enumerate(ws) if rel[i] >= tau and (not listed_only or R[(img, w)].get("listed"))]
        if a.oracle:
            keep = [i for i, w in enumerate(ws) if R[(img, w)]["area"] >= a.oracle]
        out = np.full(M.shape[1:], 255, np.uint8)
        if not keep:
            return out
        if rule.startswith("dedup"):            # drop a word whose mask mostly overlaps masks of words kept before it (order: retention)
            ov = float(rule[5:] or 0.5); ret_ = {i: R[(img, ws[i])]["gmean"] / max(R[(img, ws[i])]["nmean"], 1e-12) for i in keep}
            B = {i: M[i] >= a.thr for i in keep}; kept = []
            groups = ([i for i in keep if ws[i] in THINGS], [i for i in keep if ws[i] not in THINGS])
            for grp in groups:
                acc = np.zeros(M.shape[1:], bool)
                for i in sorted(grp, key=lambda i: -ret_[i]):
                    if B[i].sum() == 0 or (B[i] & acc).sum() / B[i].sum() < ov:
                        kept.append(i); acc |= B[i]
            st = [i for i in kept if ws[i] not in THINGS]; th = [i for i in kept if ws[i] in THINGS]
            if st:
                Ms = M[st]; am = Ms.argmax(0); mx = Ms.max(0)
                for j, i in enumerate(st):
                    out[(am == j) & (mx >= a.thr)] = idx[ws[i]]
            for i in sorted(th, key=lambda i: -(M[i] >= a.thr).sum()):
                out[M[i] >= a.thr] = idx[ws[i]]
            return out
        if rule.startswith("raw"):
            import torch, torch.nn.functional as Fn
            Rw = Fn.interpolate(torch.from_numpy(z["raw"][keep])[None], size=M.shape[1:], mode="bilinear", align_corners=False)[0].numpy()
            if rule in ("rawmask", "rawmask2"):
                Rw = np.where(M[keep] >= a.thr, Rw + 1e3, Rw)
            am = Rw.argmax(0)
            for j, i in enumerate(keep):
                out[am == j] = idx[ws[i]]
            if rule == "rawmask2":                  # pixels in no walk mask stay unlabeled
                out[(M[keep] >= a.thr).sum(0) == 0] = 255
            return out
        if rule.startswith("w"):                 # weighted argmax: map x per-word scale (raw gated max / mean / retention)
            f = {"wgmax": lambda r: r["gmax"], "wgmean": lambda r: r["gmean"], "wret": lambda r: r["gmean"] / max(r["nmean"], 1e-12)}[rule]
            sc = np.array([f(R[(img, ws[i])]) for i in keep]); sc = sc / sc.max()
            Mk = M[keep] * sc[:, None, None]; am = Mk.argmax(0); mx = M[keep].max(0)
            for j, i in enumerate(keep):
                out[(am == j) & (Mk.max(0) >= a.thr * 0.5) & (M[i] >= a.thr)] = idx[ws[i]]
            return out
        if rule == "argmax":
            Mk = M[keep]; am = Mk.argmax(0); mx = Mk.max(0)
            for j, i in enumerate(keep):
                out[(am == j) & (mx >= a.thr)] = idx[ws[i]]
        else:                                    # things first (smallest mask on top), then stuff by argmax
            st = [i for i in keep if ws[i] not in THINGS]; th = [i for i in keep if ws[i] in THINGS]
            if st:
                Ms = M[st]; am = Ms.argmax(0); mx = Ms.max(0)
                for j, i in enumerate(st):
                    out[(am == j) & (mx >= a.thr)] = idx[ws[i]]
            for i in sorted(th, key=lambda i: -(M[i] >= a.thr).sum()):
                out[M[i] >= a.thr] = idx[ws[i]]
        return out
    T = {img: truth(np.load(d / f"{Path(img).stem}_sf.npz")["lab"]) for img in imgs}
    best = None; RULES = a.rules.split(",")
    for rule in RULES:
        for tau in [float(t) for t in a.tau.split(",")]:
            for lo in ((False, True) if any(r.get("listed") is False for r in rows) else (False,)):
                m, pc = miou([(merge(i, rule, tau, lo), T[i]) for i in imgs])
                print(f"merge {rule:7s} tau {tau:.2f} listed-only {lo!s:5s} mIoU {m:.1f} | " + " ".join(f"{w}:{100 * v:.0f}" for w, v in pc.items()))
                if best is None or m > best[0]:
                    best = (m, rule, tau, lo)
    print("best", best)
    if a.panels:
        from PIL import Image
        _, rule, tau, lo = best; P = np.vstack([PAL[CSW[w][0]] for w in words] + [np.zeros((1, 3), np.uint8)] * 238)
        for img in imgs[: int(a.panels)]:
            im = np.asarray(Image.open(Path(json.loads((d / "src.json").read_text())["images"]) / img).convert("RGB")) if (d / "src.json").exists() else None
            m = merge(img, rule, tau, lo); t = T[img]
            cm, ct = P[np.minimum(m, 17)], P[np.minimum(t, 17)]; cm[m == 255] = 0; ct[t == 255] = 0
            row = np.concatenate(([im] if im is not None else []) + [ct, cm], 1)
            Image.fromarray(row).resize((row.shape[1] // 2, row.shape[0] // 2)).save(d / f"{Path(img).stem}_fused.jpg", quality=85)

if __name__ == "__main__":
    main()
