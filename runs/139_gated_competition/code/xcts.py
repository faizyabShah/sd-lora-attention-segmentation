"""Score Context dev: ours arms (K1/K8 x g0W1 g1W1 g0W2 g1W2 nogW1 nogW2) x decoders (bgc / isg / nobg) vs iSeg (Context config).
Standard mIoU over 59 classes + background (GT 0); also 'no bg' mIoU (59 classes). usage: xcts.py <set>"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
import jc_score44 as S, jc_ov42 as O
SET = sys.argv[1]; CL = json.load(open("/home/shafa/sg_comp/jc_real44/items.json"))["classes"]["context"]; NC = len(CL) + 1
D = Path("/home/shafa/sg_comp/tmp/cs/ctxdev"); OURS = D / f"ours_{SET}"; ISEG = D / f"iseg_{SET}"
ITAB = S.names_tables("context")["iseg"]; IMAP = {S.label_of(ITAB, "context", c): CL.index(c) + 1 for c in CL}
STUFF = None


def iu(L, g, v):
    I = np.bincount(g[v & (L == g)], minlength=NC)[:NC]; P = np.bincount(L[v], minlength=NC)[:NC]; T = np.bincount(g[v], minlength=NC)[:NC]
    return I.astype(np.float64), (P + T - I).astype(np.float64)


def one(f):
    st = O.st; z = np.load(f); cls = [str(c) for c in z["cls"]]; idx = np.array([CL.index(c) + 1 for c in cls])
    g = np.asarray(Image.open(S.CTX_SEG / f"{f.stem}.png")).astype(np.int64); v = g != 255; H, W = g.shape; out = {}
    for k in z.files:
        if k == "cls":
            continue
        M = np.stack([st.up(st.mm(m.astype(np.float32).reshape(64, 64)), (H, W)) for m in z[k]]); bg = M[-1]; M = M[:-1]
        am = M.argmax(0); mx = M.max(0)
        for dn, fg in (("bgc", mx > bg), ("isg", mx > (1 - mx) ** 2), ("nobg", np.ones_like(mx, bool))):
            out[f"{k} {dn}"] = iu(np.where(fg, idx[am], 0), g, v)
    li = np.load(ISEG / f"{f.stem}.npz")["label"].astype(np.int64); L = np.zeros_like(li)
    for a, b in IMAP.items():
        L[li == a] = b
    out["iSeg"] = iu(L, g, v)
    return out


def miou(I, U, nobg=False):
    ok = U > 0
    if nobg:
        ok[0] = False
    return 100 * np.mean(I[ok] / U[ok])


if __name__ == "__main__":
    files = sorted(OURS.glob("*.npz"))
    with Pool(16) as p:
        R = p.map(one, files)
    P = {k: (np.stack([r[k][0] for r in R]), np.stack([r[k][1] for r in R])) for k in R[0]}
    print(f"Context {SET}: {len(files)} images")
    rows = sorted(P, key=lambda k: -miou(P[k][0].sum(0), P[k][1].sum(0)))
    for k in rows:
        I, U = P[k]; print(f"  {k:16s} mIoU {miou(I.sum(0), U.sum(0)):5.1f}  (59 cls {miou(I.sum(0), U.sum(0), True):5.1f})")
    if len(sys.argv) > 2:
        rng = np.random.default_rng(0); n = len(files)
        for a_, b_ in [x.split(":") for x in sys.argv[2:]]:
            IA, UA = P[a_]; IB, UB = P[b_]; d = miou(IA.sum(0), UA.sum(0)) - miou(IB.sum(0), UB.sum(0)); bs = []
            for _ in range(2000):
                j = rng.integers(0, n, n); bs.append(miou(IA[j].sum(0), UA[j].sum(0)) - miou(IB[j].sum(0), UB[j].sum(0)))
            lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"  {a_} − {b_}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
