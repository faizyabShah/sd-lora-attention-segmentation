"""Score run 139 captures: every array key (class rows + background row) x decoders bgc / isg / nobg, vs iSeg (true list).
usage: xjs.py ctx|voc <ours_dir> [a:b ...]   (ctx: iSeg ctxdev/iseg_dev; voc: icc+icf voc_given)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
import jc_score44 as S, jc_ov42 as O
DS = sys.argv[1]; OURS = Path(sys.argv[2])
SETN = {"ctx": "context", "voc": "voc", "coco": "coco"}[DS]
CL = json.load(open("/home/shafa/sg_comp/jc_real44/items.json"))["classes"][SETN]; NC = len(CL) + 1
ITAB = S.names_tables(SETN)["iseg"]; IMAP = {S.label_of(ITAB, SETN, c): CL.index(c) + 1 for c in CL}
ISEGD = [Path(p) for p in (sys.argv[3].split(",") if len(sys.argv) > 3 and not ":" in sys.argv[3] else
         (["/home/shafa/sg_comp/tmp/cs/ctxdev/iseg_dev", "/home/shafa/sg_comp/tmp/cs/ctxdev/iseg_conf", "/home/shafa/sg_comp/tmp/cs/ctxdev/iseg_conf2"] if DS == "ctx" else
          ["/home/shafa/sg_comp/tmp/cs/ctxdev/iseg_coco_dev", "/home/shafa/sg_comp/tmp/cs/ctxdev/iseg_coco_conf", "/home/shafa/sg_comp/tmp/cs/ctxdev/iseg_coco_conf2"] if DS == "coco" else
          ["/home/shafa/sg_comp/tmp/cs/ctxdev/iseg_voc_conf", "/home/shafa/sg_comp/tmp/cs/icc/jc_real44/iseg/voc_given", "/home/shafa/sg_comp/tmp/cs/icf/jc_real44/iseg/voc_given", "/home/shafa/sg_comp/tmp/cs/ic3/jc_real44/iseg/voc_given", "/home/shafa/sg_comp/tmp/cs/ic/jc_real44/iseg/voc_given"]))]


def iu(L, g, v):
    I = np.bincount(g[v & (L == g)], minlength=NC)[:NC]; P = np.bincount(L[v], minlength=NC)[:NC]; T = np.bincount(g[v], minlength=NC)[:NC]
    return I.astype(np.float64), (P + T - I).astype(np.float64)


def one(f):
    st = O.st; z = np.load(f); cls = [str(c) for c in z["cls"]]; idx = np.array([CL.index(c) + 1 for c in cls])
    if DS == "coco":
        zz = np.load(f"/home/shafa/sg_comp/tmp/cs/ctxdev/coco/{f.stem}.npz"); g = zz["g"]; v = zz["valid"]
    else:
        g = np.asarray(Image.open((S.CTX_SEG if DS == "ctx" else S.VOC_SEG) / f"{f.stem}.png")).astype(np.int64); v = g != 255
    H, W = g.shape; out = {}
    import os
    TR = os.environ.get("POST", "")
    for k0 in z.files:
        if k0 == "cls" or (os.environ.get("ONLY") and k0 not in os.environ["ONLY"].split(",")):
            continue
        for tau in ([None] + [float(t) for t in TR.split(",")] if TR else [None]):
          k = k0 if tau is None else f"{k0}+post{tau}"
          A = np.stack([st.mm(m.astype(np.float32)) for m in z[k0]]); C_ = A[:-1]
          if tau is not None:
            e = np.exp((C_ - C_.max(0, keepdims=True)) / tau); C_ = e / e.sum(0, keepdims=True) * C_
          M = np.stack([st.up(st.mm(m.reshape(64, 64)), (H, W)) for m in list(C_) + [A[-1]]]); bg = M[-1]; M = M[:-1]
          am = M.argmax(0); mx = M.max(0)
          for dn, fg in (("bgc", mx > bg), ("isg", mx > (1 - mx) ** 2), ("nobg", np.ones_like(mx, bool))):
            out[f"{k} {dn}"] = iu(np.where(fg, idx[am], 0), g, v)
    for d in ISEGD:
        p = d / f"{f.stem}.npz"
        if p.exists():
            li = np.load(p)["label"].astype(np.int64); L = np.zeros_like(li)
            for a, b in IMAP.items():
                L[li == a] = b
            out["iSeg"] = iu(L, g, v); break
    return out


def miou(I, U):
    ok = U > 0
    return 100 * np.mean(I[ok] / U[ok])


if __name__ == "__main__":
    files = sorted(OURS.glob("*.npz"))
    with Pool(16) as p:
        R = p.map(one, files)
    keys = [k for k in R[0] if all(k in r for r in R)]
    P = {k: (np.stack([r[k][0] for r in R]), np.stack([r[k][1] for r in R])) for k in keys}
    print(f"{DS} {OURS.name}: {len(files)} images" + ("" if "iSeg" in P else "  (no iSeg for some images)"))
    for k in sorted(P, key=lambda k: -miou(P[k][0].sum(0), P[k][1].sum(0))):
        print(f"  {k:14s} mIoU {miou(P[k][0].sum(0), P[k][1].sum(0)):5.1f}")
    rng = np.random.default_rng(0); n = len(files)
    for a_, b_ in [x.split(":") for x in sys.argv[3:] if ":" in x]:
        IA, UA = P[a_]; IB, UB = P[b_]; d = miou(IA.sum(0), UA.sum(0)) - miou(IB.sum(0), UB.sum(0)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(miou(IA[j].sum(0), UA[j].sum(0)) - miou(IB[j].sum(0), UB[j].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"  {a_} − {b_}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
