"""Run 132b (exploratory): input resolution for gate + iSeg walk + background class. PX in 512 / 640 / 768
(grid PX/8, module sides scaled), plus 512+768 average (maps compared at 64x64). Saved at 64x64 for the scorer."""
import math, sys, time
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
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method(); side0 = S92.side_of
    KW = {k: O44.keyword("voc", k, Wm) for k in VOC20}

    def walk_cls(img, key, word, px):
        g_ = px // 8; side_of = lambda m: side0(m) * px // 512
        up = lambda x, s: F.interpolate(x.reshape(1, 1, s, s), size=(g_, g_), mode="bilinear", align_corners=False)[0, 0].reshape(-1)
        rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, 100, px)
        order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < g_]
        U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
        H = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}
        PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
        ms = [m for m in order if side0(m) in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
        g = D.gates(fits, "ours", key, low, U, H); s_ = [m for m in sel if m in g]
        Gm = L76.consensus(g, s_, {m: side[m] for m in ms}, g_) if s_ else {}
        G = L76.consensus(g, s_, {"x": g_}, g_)["x"] if s_ else torch.ones(g_ * g_, device=R.DEV)
        seed = S92.mm(sum(up(CA[m] * (Gm[m].clamp(0, 1) if m in Gm else 1), side[m]) for m in ms) / len(ms))
        with torch.no_grad():
            A2 = S92.graph(PQ[1:], 1.0).mean(0)
            return S92.mm(ers(A2, seed[None]))[0], G, A2

    to64 = lambda v: S92.mm(F.interpolate(v.reshape(1, 1, math.isqrt(v.numel()), -1), size=(64, 64), mode="area").reshape(-1))
    for n_, iid in enumerate(ids100()):
        o = out / f"{iid}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB"))
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        cls = [k for k in range(20) if (gt == k + 1).any()]; res = {}; keep = {}
        with torch.no_grad():
            for px in (512, 640, 768):
                L = [walk_cls(img, *KW[VOC20[k]], px) for k in cls]
                Gmax = torch.stack([x[1] for x in L]).max(0).values
                M = torch.stack([to64(x[0]) for x in L] + [to64(S92.mm(ers(L[0][2], S92.mm(1 - Gmax)[None]))[0])])
                keep[px] = M; res[f"p{px}"] = M[:-1].half().cpu().numpy(); res[f"_bg_p{px}"] = M[-1:].half().cpu().numpy()
                del L; torch.cuda.empty_cache()
            A = torch.stack([S92.mm(x) for x in keep[512] + keep[768]]); res["p512+768"] = A[:-1].half().cpu().numpy(); res["_bg_p512+768"] = A[-1:].half().cpu().numpy()
        np.savez_compressed(o, cls=np.array(cls), **res)
        print(iid, [VOC20[k] for k in cls], f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
