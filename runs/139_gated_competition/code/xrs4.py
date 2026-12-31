"""Run 139 component ablation scorer (usage: xrs4.py <set> xr4/<set>): additive ladder + leave-one-out, paired bootstrap.
Run 139 real-set scorer (usage: xrs3.py <set> <ours_dir>): keys base / gm10 / cm10 x bgc / isg vs iSeg given.\nScore run 131: ours (K1/K4/K8 x bgc/isg) vs iSeg _given, standard dataset mIoU (classes + background), per set.
usage: xrs.py <set>"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
import jc_score44 as S, jc_ov42 as O
SET = sys.argv[1]
IT = json.load(open("/home/shafa/sg_comp/jc_real44/items.json"))
CL = IT["classes"][SET]; NC = len(CL) + 1
OURS = Path(sys.argv[2]); ISEG = Path(f"/home/shafa/sg_comp/jc_real44/iseg/{SET}_given")
BYIMG = {}
for x in IT[SET]:
    BYIMG.setdefault(f"{int(x['img']):012d}" if SET == "coco" else str(x["img"]), []).append(x)
ITAB = S.names_tables(SET)["iseg"]; IMAP = {S.label_of(ITAB, SET, c): CL.index(c) + 1 for c in CL}


def gt_of(name):
    if SET == "voc":
        g = np.asarray(Image.open(S.VOC_SEG / f"{name}.png")).astype(np.int64); return g, g != 255
    if SET == "context":
        g = np.asarray(Image.open(S.CTX_SEG / f"{name}.png")).astype(np.int64); return g, g != 255
    g = None; ign = None
    for x in BYIMG[name]:
        z = np.load(O.WORK / "masks" / f"{x['id'][len('coco_'):]}.npz")
        if g is None:
            g = np.zeros(z["truth"].shape, np.int64); ign = np.zeros(z["truth"].shape, bool)
        g[z["truth"]] = CL.index(x["cls"]) + 1; ign |= z["ignore"]
    return g, ~ign


def iu(L, g, v):
    I = np.bincount(g[v & (L == g)], minlength=NC)[:NC]; P = np.bincount(L[v], minlength=NC)[:NC]; T = np.bincount(g[v], minlength=NC)[:NC]
    return I.astype(np.float64), (P + T - I).astype(np.float64)


def one(f):
    st = O.st; name = f.stem; z = np.load(f); cls = [str(c) for c in z["cls"]]; idx = np.array([CL.index(c) + 1 for c in cls])
    g, v = gt_of(name); H, W = g.shape; out = {}
    prim = [x["cls"] for x in BYIMG[name] if x["primary"]]
    for K in [k for k in z.files if k != "cls"]:
        M = np.stack([st.up(st.mm(m.astype(np.float32).reshape(64, 64)), (H, W)) for m in z[K]]); bg = M[-1]; M = M[:-1]
        am = M.argmax(0); mx = M.max(0)
        for dn, fg in (("bgc", mx > bg), ("isg", mx > (1 - mx) ** 2)):
            L = np.where(fg, idx[am], 0)
            out[f"{K} {dn}"] = (*iu(L, g, v), {c: float(((L == CL.index(c) + 1) & (g == CL.index(c) + 1) & v).sum() / max((((L == CL.index(c) + 1) | (g == CL.index(c) + 1)) & v).sum(), 1)) for c in prim})
    li = np.load(ISEG / f"{name}.npz")["label"].astype(np.int64); L = np.zeros_like(li)
    for a, b in IMAP.items():
        L[li == a] = b
    out["iSeg given"] = (*iu(L, g, v), {c: float(((L == CL.index(c) + 1) & (g == CL.index(c) + 1) & v).sum() / max((((L == CL.index(c) + 1) | (g == CL.index(c) + 1)) & v).sum(), 1)) for c in prim})
    return out


def miou(I, U, nobg=False):
    ok = U > 0
    if nobg:
        ok[0] = False
    return 100 * np.mean(I[ok] / U[ok])


if __name__ == "__main__":
    files = sorted(OURS.glob("*.npz")); assert len(files) == len(list(ISEG.glob("*.npz"))), (len(files), len(list(ISEG.glob("*.npz"))))
    with Pool(int(__import__("os").environ.get("NP", "32"))) as p:
        R = p.map(one, files, chunksize=8)
    P = {}
    for k in R[0]:
        I = np.stack([r[k][0] for r in R]); U = np.stack([r[k][1] for r in R]); t1 = {}
        for r in R:
            for c, x in r[k][2].items():
                t1.setdefault(c, []).append(x)
        P[k] = (I, U, 100 * np.mean([np.mean(x) for x in t1.values()]))
    print(f"{SET}: {len(files)} images, {NC - 1} classes + background")
    for k, (I, U, t1) in P.items():
        extra = f"  (no bg {miou(I.sum(0), U.sum(0), True):5.1f})" if SET == "context" else ""
        print(f"  {k:11s} mIoU {miou(I.sum(0), U.sum(0)):5.1f}{extra}  Task1 {t1:5.1f}")
    rng = np.random.default_rng(0); n = len(files)

    def dd(a, b, lab=""):
        IA, UA, _ = P[a]; IB_, UB_, _ = P[b]; d = miou(IA.sum(0), UA.sum(0)) - miou(IB_.sum(0), UB_.sum(0)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(miou(IA[j].sum(0), UA[j].sum(0)) - miou(IB_[j].sum(0), UB_[j].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"  {lab}{a} − {b}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print("  ladder:")
    for a, b, lab in [("base bgc", "base_nw bgc", "+ iSeg walk"), ("base isg", "base bgc", "+ iSeg decoder"), ("mb isg", "base isg", "+ joint-prompt seed"),
                      ("cm10 isg", "mb isg", "+ competition (no gate)"), ("gm10 isg", "cm10 isg", "+ gate in competition"), ("gm10 isg", "base_nw bgc", "total")]:
        dd(a, b, f"{lab:26s} ")
    print("  leave one out (from full method):")
    for a, b, lab in [("gm10 isg", "gb10 isg", "joint-prompt seed"), ("gm10 isg", "mb isg", "gated competition"), ("gm10 isg", "ug isg", "gate everywhere"),
                      ("gm10 isg", "gm10_nw isg", "iSeg walk"), ("gm10 isg", "gm10 bgc", "iSeg decoder"), ("gm10 isg", "iSeg given", "vs iSeg")]:
        dd(a, b, f"{lab:26s} ")
