"""Run 129b: 32-res gate variants (up_blocks.2 gates alone / averaged / geometric mean with 8+up16 / pooled consensus), with and without present-class negatives.\nRun 129 (exploratory): gate fixes for weak classes, on gate + iSeg walk, true class list (multi-class).
  base     run 124 pipeline (gate MK4 head, 8+up16 consensus, iSeg walk)
  pcn      present-class negatives: other present classes' positive profiles added to this class's negative centroids
  fill     gate hole filling: binary gate (>=0.5) holes filled, gate = max(gate, filled)
  dil      gate dilated (3x3 max pool at 64)
  gain8    sigmoid gain 8 instead of 4
  pcn+fill
each with _bg_ (1 - max gate over present classes, walked)."""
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
    from scipy.ndimage import binary_fill_holes
    import jc_d118 as D18
    D, S92, S93 = D18.D, D18.S92, D18.S93
    import jc_lab76 as L76, jc_sd94 as S4
    import jc_realvoc as R, jc_ours44 as O44
    from jc_real44 import VOC20
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method()
    KW = {k: O44.keyword("voc", k, Wm) for k in VOC20}; side_of = S92.side_of
    up64 = lambda x, s: F.interpolate(x.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0].reshape(-1)

    def fillg(G):
        b = binary_fill_holes((G >= 0.5).reshape(64, 64).cpu().numpy())
        return torch.maximum(G, torch.from_numpy(b.reshape(-1).astype(np.float32)).to(G.device))

    def dil(G):
        return F.max_pool2d(G.reshape(1, 1, 64, 64), 3, 1, 1).reshape(-1)

    for n_, iid in enumerate(ids100()):
        o = out / f"{iid}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB"))
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        cls = [k for k in range(20) if (gt == k + 1).any()]; keys = [KW[VOC20[k]][0] for k in cls]; K = len(cls)
        P = []
        for j, k in enumerate(cls):
            key, word = KW[VOC20[k]]
            rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, 100, S92.PX)
            order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
            U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
            H = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}
            PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
            ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
            with torch.no_grad():
                A2 = S92.graph(PQ[1:], 1.0).mean(0)
            gd = {}
            up32 = [m for m in low if m.startswith("up_blocks.2.")]
            for m in sel + [m for m in up32 if m not in sel]:
                h = S93.heads_split(U[m], H[m]); mo = fits.head["mo"].get((key, m)); C4 = fits.head["neg"].get((key, m))
                if mo is None or C4 is None:
                    continue
                gd.setdefault("base", {})[m] = S93.g_multi(h, mo, C4[4], 4.0)
                gd.setdefault("gain8", {})[m] = S93.g_multi(h, mo, C4[4], 8.0)
                others = [fits.head["mo"][(kk, m)] for kk in keys if kk != key and (kk, m) in fits.head["mo"]]
                gd.setdefault("pcn", {})[m] = S93.g_multi(h, mo, torch.cat([C4[4]] + [x[None].to(C4[4]) for x in others]), 4.0) if others else gd["base"][m]
            G = {}
            for nm in ("base", "pcn"):
                g = gd[nm]; s16 = [m for m in sel if m in g]; s32 = [m for m in up32 if m in g]
                G[nm] = L76.consensus(g, s16, {"x": 64}, 64)["x"]
                g32 = L76.consensus(g, s32, {"x": 64}, 64)["x"]
                G[nm + "_32"] = g32; G[nm + "_avg32"] = (G[nm] + g32) / 2; G[nm + "_mul32"] = (G[nm] * g32).sqrt()
                G[nm + "_all"] = L76.consensus(g, s16 + s32, {"x": 64}, 64)["x"]
            seeds = {}
            for nm, g64 in G.items():                               # gate each module from the 64-res consensus (area-resampled), as consensus does
                v = 0
                for m in ms:
                    gm = g64.reshape(1, 1, 64, 64) if side[m] == 64 else F.interpolate(g64.reshape(1, 1, 64, 64), size=(side[m], side[m]), mode="area")
                    v = v + up64(CA[m] * gm.reshape(-1).clamp(0, 1), side[m])
                seeds[nm] = S92.mm(v / len(ms))
            P.append((seeds, G, A2))
        res = {}
        with torch.no_grad():
            for nm in P[0][0]:
                Gmax = torch.stack([x[1][nm] for x in P]).max(0).values
                maps = [S92.mm(ers(P[j][2], P[j][0][nm][None]))[0] for j in range(K)]
                res[nm] = np.stack([m.half().cpu().numpy() for m in maps])
                res["_bg_" + nm] = S92.mm(ers(P[0][2], S92.mm(1 - Gmax)[None]))[0].half().cpu().numpy()[None]
        np.savez_compressed(o, cls=np.array(cls), **res)
        del P; torch.cuda.empty_cache()
        print(iid, [VOC20[k] for k in cls], f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
