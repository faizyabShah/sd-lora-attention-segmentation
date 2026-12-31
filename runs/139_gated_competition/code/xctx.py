"""Run 139: Context TRAIN dev (ctxdev/sets.json), run 138 system arms in one pass: gate g0 (current) / g1 (+confuser negatives, VOC words only) / nog (no gate) x walk W1 (iSeg VOC: 8, 0.015) / W2 (iSeg Context: 5, 0.002). Keys K1_<arm>, K8_<arm>; last row = background map.\nRun 138: as run 131 (K = 8) with confuser negatives (run 135 cn2) in the same pass: keys K1/K8 (current gate), K1cn/K8cn.\nRun 131: best multi-class system on the real sets, true class list (each image's primary classes, the same list iSeg's
`_given` runs used). Per class: gate (run 118 NEGATE, head MK4, 8+up16) x cross-attention seed -> iSeg walk; background map
= iSeg walk of (1 - max over listed classes of the gate). Mean of walked maps over K noise draws; K = 1, 4, 8 saved.
usage: xr.py --set voc|context|coco --out DIR --shard i/n"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from xc import ers
ROOT = Path("/home/shafa/sd-lora-attention-segmentation")
ITEMS = Path("/home/shafa/sg_comp/jc_real44/items.json")


def photos(s):
    S = json.loads(Path("/home/shafa/sg_comp/tmp/cs/ctxdev/sets.json").read_text())[s]
    return [(x["img"], (str(ROOT / x["path"]), x["cls"])) for x in S]


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--kwset", default="context"); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--K", type=int, default=8); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); si, sn = map(int, a.shard.split("/"))
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_d118 as D18
    D, S92, S93 = D18.D, D18.S92, D18.S93
    import jc_lab76 as L76, jc_sd94 as S4
    import jc_realvoc as R, jc_ours44 as O44
    CN = {k: v.to(R.DEV) for k, v in torch.load("/home/shafa/sg_comp/tmp/cs/cf/conf_neg.pt", weights_only=False).items()}
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method(); side_of = S92.side_of
    up64 = lambda x, s: F.interpolate(x.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0].reshape(-1)
    nog = 0

    def cls_pass(img, key, word, noise):
        nonlocal nog
        R.NOISE_SEED = noise
        rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, 100, S92.PX)
        order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
        U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
        H = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}
        PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
        ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
        g0 = D.gates(fits, "ours", key, low, U, H); outs = []
        g1 = dict(g0)
        for m in sel:
            mo = fits.head["mo"].get((key, m)); C4 = fits.head["neg"].get((key, m)); S_ = CN.get((key, m))
            if mo is not None and C4 is not None and S_ is not None:
                g1[m] = S93.g_multi(S93.heads_split(U[m], H[m]), mo, torch.cat([C4[4], S_[:2].to(C4[4])]), 4.0)
        with torch.no_grad():
            A2 = S92.graph(PQ[1:], 1.0).mean(0)
        for gi, g in enumerate((g0, g1, None)):
            s_ = [m for m in sel if g is not None and m in g]
            if g is not None and not s_:
                nog += 1
            Gm = L76.consensus(g, s_, {m: side[m] for m in ms}, 64) if s_ else {}
            G64 = L76.consensus(g, s_, {"x": 64}, 64)["x"] if s_ else torch.ones(4096, device=R.DEV)
            seed = S92.mm(sum(up64(CA[m] * (Gm[m].clamp(0, 1) if m in Gm else 1), side[m]) for m in ms) / len(ms))
            with torch.no_grad():
                outs.append(((S92.mm(ers(A2, seed[None]))[0], S92.mm(ers(A2, seed[None], it=5, ent=0.002))[0]), G64))
        return outs, A2

    for n_, (name, (path, qcls)) in enumerate(photos(a.set)):
        o = out / f"{name}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(path).convert("RGB")); kw = [O44.keyword(a.kwset, q, Wm) for q in qcls]
        ARMS = [("g0W1", 0, 0), ("g1W1", 1, 0), ("g0W2", 0, 1), ("g1W2", 1, 1), ("nogW1", 2, 0), ("nogW2", 2, 1)]
        acc = {n: None for n, _, _ in ARMS}; res = {}
        with torch.no_grad():
            for nz in range(a.K):
                L = [cls_pass(img, k, w, nz) for k, w in kw]
                for an, gi, wi in ARMS:
                    Gmax = torch.stack([x[0][gi if gi < 2 else 0][1] for x in L]).max(0).values
                    bgs = S92.mm(1 - Gmax)[None]
                    bgw = S92.mm(ers(L[0][1], bgs))[0] if wi == 0 else S92.mm(ers(L[0][1], bgs, it=5, ent=0.002))[0]
                    E = torch.stack([x[0][gi][0][wi] for x in L] + [bgw])
                    acc[an] = E if acc[an] is None else acc[an] + E
                    if nz + 1 in (1, a.K):
                        res[f"K{nz + 1}_{an}"] = torch.stack([S92.mm(x) for x in acc[an]]).half().cpu().numpy()
                del L
        np.savez_compressed(o, cls=np.array(qcls), **res)
        torch.cuda.empty_cache()
        print(a.set, name, len(qcls), f"{time.perf_counter() - t0:.1f}s nogate-passes {nog}", flush=True)


if __name__ == "__main__":
    main()
