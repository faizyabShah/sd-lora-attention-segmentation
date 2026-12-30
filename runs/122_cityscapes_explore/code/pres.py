"""Presence check for queried words, evaluated against SegFormer pseudo truth (scoring only).
Scores (label-free): CLIP softmax of the word among the queried class names for its mask crop / box crop; gate retention.
Rules keep a word if score >= tau, then things-first merge. Reports presence AUC and dataset mIoU (18 classes)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from seg import CSW, PAL
from fuse import THINGS, auc

SRC = {}
WORDS = list(CSW); IDX = {w: i for i, w in enumerate(WORDS)}


def load(d, arm="ours"):
    d = Path(d); rows = [r for r in json.loads((d / "rows.json").read_text()) if r["arm"] == arm]
    R = {(r["img"], r["word"]): r for r in rows}; z = np.load(d / ("clip.npz" if arm == "ours" else f"clip_{arm}.npz"))
    C = {str(k): l for k, l in zip(z["keys"], z["logits"])}
    return R, C


def scores(R, C, img, ws, kind):
    """per queried word: presence score; 0 if mask empty"""
    out = {}
    q = [IDX[w] for w in ws]
    if "+" in kind:                     # max over crop kinds
        parts = [scores(R, C, img, ws, k) for k in kind.split("+")]
        return {w: max(p_[w] for p_ in parts) for w in ws}
    for w in ws:
        r = R[(img, w)]
        if kind == "ret":
            out[w] = r["gmean"] / max(r["nmean"], 1e-12); continue  # normalised by max below
        if kind == "all":
            out[w] = 1.0; continue
        k = f"{img}|{w}|{'mask' if kind.startswith('rank') else kind.split('_')[0]}"
        if k not in C:
            out[w] = 0.0; continue
        l = C[k]
        if kind.startswith("rank"):     # 1 / rank of the word among all 18 names (keep if rank <= k  <=>  score >= 1/k)
            out[w] = 1.0 / (1 + int((l > l[IDX[w]]).sum())); continue
        if kind.endswith("_q"):        # softmax among queried names
            e = np.exp(l[q] - l[q].max()); p = e / e.sum(); out[w] = float(p[ws.index(w)])
        else:                          # softmax among all 18
            e = np.exp(l - l.max()); p = e / e.sum(); out[w] = float(p[IDX[w]])
    if kind == "ret" and out:
        mx = max(out.values()); out = {w: v / mx for w, v in out.items()}
    return out


def truth(lab):
    t = np.full(lab.shape, 255, np.uint8)
    for w, ids in CSW.items():
        t[np.isin(lab, ids)] = IDX[w]
    return t


import os
MERGE = os.environ.get("MERGE", "things")


def merge(M, ws, keep, thr=0.55):
    out = np.full(M.shape[1:], 255, np.uint8)
    if MERGE == "area":            # every word painted largest-first (smaller masks on top)
        for i in sorted(keep, key=lambda i: -(M[i] >= thr).sum()):
            out[M[i] >= thr] = IDX[ws[i]]
        return out
    if MERGE == "stuffarea":       # stuff painted largest-first, things on top (smallest last)
        st = [i for i in keep if ws[i] not in THINGS]; th = [i for i in keep if ws[i] in THINGS]
        for i in sorted(st, key=lambda i: -(M[i] >= thr).sum()) + sorted(th, key=lambda i: -(M[i] >= thr).sum()):
            out[M[i] >= thr] = IDX[ws[i]]
        return out
    if MERGE == "sharp":           # stuff by argmax of maps raised to power 4 (peaky maps win), things on top
        M = M.copy(); st = [i for i in keep if ws[i] not in THINGS]
        for i in st:
            M[i] = M[i] ** 4
    st = [i for i in keep if ws[i] not in THINGS]; th = [i for i in keep if ws[i] in THINGS]
    if st:
        Ms = M[st]; am = Ms.argmax(0); mx = Ms.max(0)
        for j, i in enumerate(st):
            out[(am == j) & (mx >= thr)] = IDX[ws[i]]
    for i in sorted(th, key=lambda i: -(M[i] >= thr).sum()):
        out[M[i] >= thr] = IDX[ws[i]]
    return out


class Acc:
    def __init__(s): s.I = np.zeros(len(WORDS)); s.U = np.zeros(len(WORDS))
    def add(s, p, t):
        v = t != 255
        for k in range(len(WORDS)):
            pk, tk = (p == k) & v, t == k; s.I[k] += (pk & tk).sum(); s.U[k] += (pk | tk).sum()
    def res(s):
        ok = s.U > 0; pc = {WORDS[k]: s.I[k] / s.U[k] for k in range(len(WORDS)) if ok[k]}; return 100 * np.mean(list(pc.values())), pc


def run(dirs, kinds, taus, mode, arm="ours", verbose=False):
    data = []
    for d in dirs:
        R, C = load(d, arm); d = Path(d)
        for f in sorted(x for x in d.glob(f"*_{arm}.npz") if not x.name.startswith("clip")):
            stem = f.name[:-len(f"_{arm}.npz")]; img = f"{stem}.png"; z = np.load(f); ws = [str(w) for w in z["words"]]
            sel = [i for i, w in enumerate(ws) if mode == "all" or R[(img, w)].get("listed")]
            SRC[img] = Path(json.loads((d / "src.json").read_text())["images"]) / img
            data.append((img, ws, sel, z["maps"].astype(np.float32), truth(np.load(d / f"{stem}_sf.npz")["lab"]), R, C))
    res = {}
    for kind in kinds:
        S, Y = [], []
        for img, ws, sel, M, T, R, C in data:
            sc = scores(R, C, img, [ws[i] for i in sel], kind)
            for i in sel:
                S.append(sc[ws[i]]); Y.append(R[(img, ws[i])]["area"] >= 0.01)
        a_ = auc(S, Y) if kind != "all" else 0.5
        for tau in (taus if kind not in ("all", "oracle") else [0]):
            A = Acc()
            for img, ws, sel, M, T, R, C in data:
                if kind == "oracle":
                    keep = [i for i in sel if R[(img, ws[i])]["area"] >= 0.01]
                else:
                    sc = scores(R, C, img, [ws[i] for i in sel], kind); keep = [i for i in sel if sc[ws[i]] >= tau]
                L = merge(M, ws, keep)
                if os.environ.get("SP"):
                    from PIL import Image
                    L = sp_vote(M, ws, keep, np.asarray(Image.open(SRC[img]).convert("RGB")), L, n=int(os.environ["SP"]))
                A.add(L, T)
            m, pc = A.res(); res[(kind, tau)] = m
            print(f"{mode:6s} {kind:8s} AUC {a_:.3f} tau {tau:.2f} mIoU {m:.1f}" + (" | " + " ".join(f"{w}:{100 * v:.0f}" for w, v in pc.items()) if verbose else ""), flush=True)
    return res


def sp_vote(M, ws, keep, img_rgb, base, n=300, thr=0.55):
    """superpixel majority vote of a merged label map (label-free smoothing to image edges)"""
    from skimage.segmentation import slic
    S = slic(img_rgb, n_segments=n, compactness=10, start_label=0)
    out = base.copy()
    for s_ in np.unique(S):
        m = S == s_; v = base[m]; c = np.bincount(v, minlength=256); out[m] = c.argmax()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dirs", required=True); ap.add_argument("--mode", default="all,listed")
    ap.add_argument("--kinds", default="all,oracle,ret,mask,mask_q,box,box_q"); ap.add_argument("--taus", default="0.02,0.05,0.1,0.2,0.3,0.5")
    ap.add_argument("--verbose", action="store_true"); ap.add_argument("--arm", default="ours"); a = ap.parse_args()
    for mode in a.mode.split(","):
        taus = [float(t) for t in a.taus.split(",")]
        run(a.dirs.split(","), a.kinds.split(","), taus, mode, arm=a.arm, verbose=a.verbose)
