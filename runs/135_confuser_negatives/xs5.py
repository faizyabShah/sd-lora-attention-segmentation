"""Run 137: joint-profile gates (jf/joint_*.pt): lrvoc / lrall = softmax prob of the word among all words + none; lrvocL = among listed classes + none; base*lrvoc geometric mean.\nRun 135: confuser negatives (cf/conf_neg.pt): appended (cn), first 2 appended (cn2), replacing (cnonly).\nRun 134: spill negatives (spill.pt) added to / replacing the gate negatives.\nRun 129 (exploratory): gate fixes for weak classes, on gate + iSeg walk, true class list (multi-class).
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
    JF = {v: {m: {kk: (vv.to(R.DEV) if hasattr(vv, "to") else vv) for kk, vv in d.items()} for m, d in torch.load(f"/home/shafa/sg_comp/tmp/cs/jf/joint_{v}.pt", weights_only=False).items()} for v in ("voc", "all")}
    CN = {k: v.to(R.DEV) for k, v in torch.load("/home/shafa/sg_comp/tmp/cs/cf/conf_neg.pt", weights_only=False).items()}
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
            for m in sel:
                h = S93.heads_split(U[m], H[m]); mo = fits.head["mo"].get((key, m)); C4 = fits.head["neg"].get((key, m))
                if mo is None or C4 is None:
                    continue
                gd.setdefault("base", {})[m] = S93.g_multi(h, mo, C4[4], 4.0)
                S_ = CN.get((key, m))
                if S_ is not None:
                    gd.setdefault("cn", {})[m] = S93.g_multi(h, mo, torch.cat([C4[4], S_.to(C4[4])]), 4.0)
                    gd.setdefault("cnonly", {})[m] = S93.g_multi(h, mo, S_.to(C4[4]), 4.0)
                    gd.setdefault("cn2", {})[m] = S93.g_multi(h, mo, torch.cat([C4[4], S_[:2].to(C4[4])]), 4.0)
                else:
                    for nm in ("cn", "cnonly", "cn2"):
                        gd.setdefault(nm, {})[m] = gd["base"][m]
                hf = h * (H[m] ** 0.5)
                for v, JJ in JF.items():
                    jm = JJ.get(m)
                    if jm is None or key not in jm["words"]:
                        continue
                    lg = hf @ jm["W"].T + jm["b"]; wi = jm["words"].index(key)
                    pw = lg.softmax(-1)[:, wi]; gd.setdefault(f"lr{v}", {})[m] = pw
                    if v == "voc":
                        gd.setdefault("base*lrvoc", {})[m] = (gd["base"][m].clamp(min=0) * pw).sqrt()
                        idx = [jm["words"].index(kk) for kk in keys] + [len(jm["words"]) - 1]
                        gd.setdefault("lrvocL", {})[m] = lg[:, idx].softmax(-1)[:, keys.index(key)]
            G = {nm: L76.consensus(g, list(g), {"x": 64}, 64)["x"] for nm, g in gd.items()}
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
