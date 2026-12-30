"""Run 128 (exploratory): new ideas on top of gate + walk (single prompt, true class list). Dev images 400-600.
  E / R        iSeg walk / our R2, noise 0 (references)
  Eflip        mean of E and E on the horizontally flipped photo (flipped back)
  Enorm        seeds normalised across present classes (s_c / sum_k s_k) before the walk
  Ecomp        joint competitive walk: classes + background walked together, each step x_c *= x_c / sum_k x_k
  Eclu         walk output averaged inside 32 k-means clusters of the self-attention rows
  Ebgs         background seed = 1 - max class seed (not gate)
every variant stores _bg_<v> (background map) for the bgc decoder."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from voc_mc import ids100, VOC
from xc import ers


def kmeans(X, k=32, it=15):
    import torch
    g = torch.linspace(0, X.shape[0] - 1, k, device=X.device).long(); C = X[g].clone()
    for _ in range(it):
        lab = (X @ C.T).argmax(1)
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = torch.nn.functional.normalize(X[m].mean(0), dim=0)
    return lab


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

    def cls_pass(img, word, key):
        R.NOISE_SEED = 0
        rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, 100, S92.PX)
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
            A2 = S92.graph(PQ[1:], 1.0).mean(0)
            R2 = S92.r2(S92.graph(PQ, float(c["tau"])), torch.stack([seed, S92.mm(1 - G64)]), float(c["alpha"]))
        return seed, G64, A2, R2

    def flipmap(v):
        return v.reshape(64, 64).flip(-1).reshape(-1)

    for n_, iid in enumerate(ids100()):
        o = out / f"{iid}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB"))
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        cls = [k for k in range(20) if (gt == k + 1).any()]; K = len(cls)
        P = [cls_pass(img, KW[VOC20[k]][1], KW[VOC20[k]][0]) for k in cls]
        Pf = [cls_pass(np.ascontiguousarray(img[:, ::-1]), KW[VOC20[k]][1], KW[VOC20[k]][0]) for k in cls]
        res = {}

        def put(name, maps, bg):
            res[name] = np.stack([m.half().cpu().numpy() for m in maps]); res["_bg_" + name] = bg.half().cpu().numpy()[None]

        with torch.no_grad():
            A = P[0][2]
            S = torch.stack([x[0] for x in P]); Gmax = torch.stack([x[1] for x in P]).max(0).values; bg = S92.mm(1 - Gmax)
            E = [S92.mm(ers(P[j][2], S[j][None]))[0] for j in range(K)]; Ebg = S92.mm(ers(A, bg[None]))[0]
            put("E", E, Ebg)
            put("R", [P[j][3][0] for j in range(K)], P[0][3][1])
            Sf = [x[0] for x in Pf]; Gf = S92.mm(1 - torch.stack([x[1] for x in Pf]).max(0).values)
            Ef = [flipmap(S92.mm(ers(Pf[j][2], Sf[j][None]))[0]) for j in range(K)]; Efbg = flipmap(S92.mm(ers(Pf[0][2], Gf[None]))[0])
            put("Eflip", [S92.mm(E[j] + Ef[j]) for j in range(K)], S92.mm(Ebg + Efbg))
            Sn = S / S.sum(0, keepdim=True).clamp_min(1e-6)
            put("Enorm", [S92.mm(ers(P[j][2], S92.mm(Sn[j])[None]))[0] for j in range(K)], Ebg)
            # joint competitive walk on the first class's graph (graphs are near-identical across single-word passes)
            T = A.T.clone(); T /= T.amax(-2, keepdim=True); T += torch.where(T == 0, torch.zeros_like(T), 0.015 * torch.log10(np.e * T.clamp_min(1e-30)))
            T = T.clamp_min(0); T /= T.sum(-1, keepdim=True)
            X = torch.cat([S, bg[None]]).T.float(); X = X - X.amin(0, keepdim=True); X = X / X.sum(0, keepdim=True).clamp_min(1e-12)
            for _ in range(8):
                X = T @ X; X = X - X.amin(0, keepdim=True); X = X / X.sum(0, keepdim=True).clamp_min(1e-12)
                Xm = X / X.amax(0, keepdim=True).clamp_min(1e-12); X = X * (Xm / Xm.sum(1, keepdim=True).clamp_min(1e-12))
                X = X / X.sum(0, keepdim=True).clamp_min(1e-12)
            put("Ecomp", [S92.mm(X[:, j]) for j in range(K)], S92.mm(X[:, K]))
            lab = kmeans(F.normalize(A, dim=1)); oh = F.one_hot(lab, 32).float(); cnt = oh.sum(0).clamp_min(1)
            cm = lambda v: S92.mm(oh @ ((oh.T @ v) / cnt))
            put("Eclu", [cm(e) for e in E], cm(Ebg))
            bgs = S92.mm(1 - S.max(0).values); put("Ebgs", E, S92.mm(ers(A, bgs[None]))[0])
        np.savez_compressed(o, cls=np.array(cls), **res)
        del P, Pf; torch.cuda.empty_cache()
        print(iid, [VOC20[k] for k in cls], f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
