"""Run 127 pooled retest (from run 126 code): R2 vs iSeg walk, 1 vs 4 noise draws, each with a background map.\nRun 126 (exploratory): robustness levers on top of run 124's winner (single prompt + gate + iSeg walk).
  n0         base (noise draw 0)                       avg2 / avg4   mean of final maps over 2 / 4 noise draws
  sav4       mean of gated seeds and graphs over 4 draws, then one walk
  gT50/gT200 seed from t100, walk graph from t50 / t200 (draw 0)
  e{ent}_{it} walk entropy / iterations grid (draw 0)
Each variant also stores its background map (1 - max gate over present classes, same walk) as _bg_<variant>."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from voc_mc import ids100, VOC
from xc import ers


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); si, sn = map(int, a.shard.split("/"))
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_d118 as D18
    D, S92, S93 = D18.D, D18.S92, D18.S93
    import jc_lab76 as L76, jc_sd94 as S4
    import jc_realvoc as R, jc_ours44 as O44
    from jc_real44 import VOC20
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method()
    KW = {k: O44.keyword("voc", k, Wm) for k in VOC20}; side_of = S92.side_of

    def up64(x, s):
        return F.interpolate(x.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0].reshape(-1)

    def cls_pass(img, word, key, t, noise):
        R.NOISE_SEED = noise
        rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, t, S92.PX)
        order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
        U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
        H = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}
        PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
        ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
        g = D.gates(fits, "ours", key, low, U, H); s_ = [m for m in sel if m in g]
        Gm = L76.consensus(g, s_, {m: side[m] for m in ms}, 64) if s_ else {}
        G64 = L76.consensus(g, s_, {"x": 64}, 64)["x"] if s_ else torch.ones(4096, device=R.DEV)
        seed = S92.mm(sum(up64(CA[m] * (Gm[m].clamp(0, 1) if m in Gm else 1), side[m]) for m in ms) / len(ms))
        with torch.no_grad():
            A2 = S92.graph(PQ[1:], 1.0).mean(0); Gr = S92.graph(PQ, float(c["tau"])).half().cpu()
        return seed, G64, A2, Gr

    for n_, iid in enumerate(ids100()):
        o = out / f"{iid}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB"))
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        cls = [k for k in range(20) if (gt == k + 1).any()]
        P = {nz: [cls_pass(img, KW[VOC20[k]][1], KW[VOC20[k]][0], 100, nz) for k in cls] for nz in range(4)}
        res = {}

        def put(name, maps, bg):
            res[name] = np.stack([m.half().cpu().numpy() for m in maps]); res["_bg_" + name] = bg.half().cpu().numpy()[None]

        with torch.no_grad():
            per = {}
            for nz in range(4):
                L = P[nz]; Gmax = torch.stack([x[1] for x in L]).max(0).values; bgs = S92.mm(1 - Gmax)
                S = torch.stack([x[0] for x in L] + [bgs])
                E = [S92.mm(ers(L[j][2], S[j][None]))[0] for j in range(len(L))] + [S92.mm(ers(L[0][2], bgs[None]))[0]]
                Rw = [S92.r2(L[j][3].cuda().float(), S[j][None], float(c["alpha"]))[0] for j in range(len(L))] + [S92.r2(L[0][3].cuda().float(), bgs[None], float(c["alpha"]))[0]]
                per[nz] = {"E": E, "R": Rw}
            for w in ("E", "R"):
                put(f"{w}n0", per[0][w][:-1], per[0][w][-1])
                avg = [S92.mm(sum(per[nz][w][j] for nz in range(4))) for j in range(len(cls) + 1)]
                put(f"{w}avg4", avg[:-1], avg[-1])
        np.savez_compressed(o, cls=np.array(cls), **res)
        del P; torch.cuda.empty_cache()
        print(iid, [VOC20[k] for k in cls], f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
