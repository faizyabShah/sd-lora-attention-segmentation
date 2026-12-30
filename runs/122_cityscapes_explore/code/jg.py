"""Joint gate rules (offline) on dumped per-class gate scores; dataset mIoU (18 classes) vs SegFormer (scoring only).
Scores at each 64x64 location for class j: G (gate) or S (positive-profile cosine), from
  'own'  : row of the class's own pass (competitors evaluated on the same pass)   | 'avg': mean over all passes.
Rules
  pres   : keep class k if it wins (argmax over queried classes of score) on >= rho of its own mask; stuff largest-first merge
  share  : maps x (softmax share over queried classes, temperature T)^1, then argmax over shared maps where max >= thr*?; things on top
  pres+share : presence filter then share assignment among kept classes
  feat   : label = argmax of score over queried classes (attention not used) -- diagnostic"""
import argparse, os, sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
import pres
from pres import load, truth, WORDS, IDX, Acc
from fuse import THINGS


def up(x, H):
    return F.interpolate(torch.from_numpy(x.astype(np.float32))[None], size=(H, H), mode="bilinear", align_corners=False)[0].numpy()


def score(z, sel, src, which):
    if which in ("Sz", "Sc", "SG"):
        S_ = z["S"].astype(np.float32)
        if which == "Sz":      # per (pass, class) z-score over the image's locations
            A = (S_ - S_.mean((2, 3), keepdims=True)) / (S_.std((2, 3), keepdims=True) + 1e-6)
        elif which == "Sc":    # centred per (pass, class)
            A = S_ - S_.mean((2, 3), keepdims=True)
        else:
            A = S_ * z["G"].astype(np.float32)
    else:
        A = z[which].astype(np.float32)                                 # [P, K, 64, 64]
    if src == "own":
        return np.stack([A[k, sel] for k in sel])                       # [n(pass k), n(classes), 64, 64] -> use per-class row
    return A[:, sel].mean(0)                                            # [n, 64, 64]


def run(dirs, mode, rules, verbose):
    data = []
    for d in dirs:
        d = Path(d); R, C = load(d)
        for f in sorted(x for x in d.glob("*_ours.npz") if not x.name.startswith("clip")):
            stem = f.name[:-len("_ours.npz")]; img = f"{stem}.png"; jf = d / f"{stem}_jg.npz"
            if not jf.exists():
                continue
            z = np.load(f); ws = [str(w) for w in z["words"]]; assert ws == WORDS, ws
            sel = [i for i, w in enumerate(ws) if mode == "all" or R[(img, w)].get("listed")]
            data.append((img, sel, z["maps"].astype(np.float32), dict(np.load(jf)), truth(np.load(d / f"{stem}_sf.npz")["lab"]), R, C))
    print(f"{mode}: {len(data)} images", flush=True)
    for rule in rules:
        A = Acc()
        nm, *ps = rule.split(":"); P = dict(p.split("=") for p in ps)
        src, which = P.get("src", "avg"), P.get("sc", "G"); T = float(P.get("T", 0.05)); rho = float(P.get("rho", 0.3)); thr = 0.55
        for img, sel, M, z, Tr, R, C in data:
            H = M.shape[1]; Ms = M[sel]
            if nm == "keepall":
                keep = list(range(len(sel))); pres.MERGE = P.get("merge", "things"); A.add(pres.merge(Ms, [WORDS[i] for i in sel], keep), Tr); continue
            if nm == "oracle":
                keep = [j for j, i in enumerate(sel) if R[(img, WORDS[i])]["area"] >= 0.01]
            else:
                sc = score(z, sel, src, which)
                if src == "own":                                        # class j's competition uses pass j's row
                    win = np.stack([sc[j].argmax(0) == j for j in range(len(sel))])          # [n, 64, 64]
                    e = np.exp((sc - sc.max(1, keepdims=True)) / T); sh = np.stack([e[j, j] / e[j].sum(0) for j in range(len(sel))])
                else:
                    win = np.stack([sc.argmax(0) == j for j in range(len(sel))])
                    e = np.exp((sc - sc.max(0, keepdims=True)) / T); sh = e / e.sum(0)
                if nm in ("pres", "pres+share"):
                    W64 = up(win.astype(np.float32), H) > 0.5; keep = []
                    for j in range(len(sel)):
                        m = Ms[j] >= thr
                        jp = bool(m.sum()) and (W64[j] & m).sum() / m.sum() >= rho
                        if "clip" in P:
                            cs = pres.scores(R, C, img, [WORDS[i] for i in sel], "fill+patch")[WORDS[sel[j]]] >= float(P.get("ctau", 0.2))
                            jp = (jp and cs) if P["clip"] == "and" else (jp or cs)
                        if jp:
                            keep.append(j)
                else:
                    keep = list(range(len(sel)))
            ws_ = [WORDS[i] for i in sel]
            if nm in ("oracle", "pres"):
                pres.MERGE = "stuffarea"; L = pres.merge(Ms, ws_, keep)
            elif nm == "feat":
                L = np.full(Ms.shape[1:], 255, np.uint8); am = up(sc if src == "avg" else np.stack([sc[j, j] for j in range(len(sel))]), H).argmax(0)
                for j in range(len(sel)):
                    L[am == j] = IDX[ws_[j]]
            else:                                                       # share assignment among kept classes
                S_ = up(sh, H); X = Ms * S_; L = np.full(Ms.shape[1:], 255, np.uint8)
                if keep:
                    Xk = X[keep]; am = Xk.argmax(0); ok = Ms[keep].max(0) >= thr
                    for jj, j in enumerate(keep):
                        L[(am == jj) & ok & (Ms[j] >= thr * float(P.get("own", 0)))] = IDX[ws_[j]]
            A.add(L, Tr)
        m, pc = A.res()
        print(f"  {rule:40s} mIoU {m:.1f}" + (" | " + " ".join(f"{w}:{100 * v:.0f}" for w, v in pc.items()) if verbose else ""), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dirs", required=True); ap.add_argument("--mode", default="all,listed")
    ap.add_argument("--rules", required=True); ap.add_argument("--verbose", action="store_true"); a = ap.parse_args()
    for mode in a.mode.split(","):
        run(a.dirs.split(","), mode, a.rules.split(","), a.verbose)
