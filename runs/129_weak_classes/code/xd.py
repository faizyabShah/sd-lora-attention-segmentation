"""Per-class gate diagnostics on VOC train 0-700 (seed-2026 shuffle). Per (image, GT class): gate AUC vs GT, gate mean in/out,
IoU (thr 0.38) of: no gate, gate, perfect gate (GT mask at 64), each through iSeg's walk. Arrays saved for panels of 4 classes."""
import sys, time, random, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from voc_mc import VOC
from xc import ers
FOCUS = ("sheep", "chair", "tv", "bus")


def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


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
    ids = (VOC / "ImageSets/Segmentation/train.txt").read_text().split(); random.Random(2026).shuffle(ids); ids = sorted(ids[:700])
    up64 = lambda x, s: F.interpolate(x.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0].reshape(-1)
    rows = []; nfocus = {f: 0 for f in FOCUS}
    for n_, iid in enumerate(ids):
        if n_ % sn != si:
            continue
        img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB")); gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        cls = [k for k in range(20) if (gt == k + 1).any()]
        for k in cls:
            key, word = KW[VOC20[k]]
            rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, 100, S92.PX)
            order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
            U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
            H = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}
            PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
            ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
            g = D.gates(fits, "ours", key, low, U, H); s_ = [m for m in sel if m in g]
            Gm = L76.consensus(g, s_, {m: side[m] for m in ms}, 64); G64 = L76.consensus(g, s_, {"x": 64}, 64)["x"]
            t = torch.from_numpy((gt == k + 1).astype(np.float32))[None, None].to(R.DEV)
            T64 = F.interpolate(t, size=(64, 64), mode="area")[0, 0].reshape(-1)
            Tm = {m: F.interpolate(t, size=(side[m], side[m]), mode="area")[0, 0].reshape(-1) for m in ms}
            sn_ = S92.mm(sum(up64(CA[m], side[m]) for m in ms) / len(ms))
            sg = S92.mm(sum(up64(CA[m] * Gm[m].clamp(0, 1), side[m]) for m in ms) / len(ms))
            so = S92.mm(sum(up64(CA[m] * Tm[m], side[m]) for m in ms) / len(ms))
            with torch.no_grad():
                A2 = S92.graph(PQ[1:], 1.0).mean(0); E = S92.mm(ers(A2, torch.stack([sn_, sg, so])))
            y = (T64 > 0.5).cpu().numpy(); G = G64.cpu().numpy(); r = {"img": iid, "cls": VOC20[k], "frac": float(T64.mean())}
            if 0 < y.sum() < len(y):
                r.update(gauc=auc(G, y), g_in=float(G[y].mean()), g_out=float(G[~y].mean()), nauc=auc(sn_.cpu().numpy(), y), sauc=auc(sg.cpu().numpy(), y))
            for nm, e in zip(("n", "g", "o"), E.cpu().numpy()):
                p = e >= 0.38; r["iou_" + nm] = float((p & y).sum() / max((p | y).sum(), 1))
            rows.append(r)
            if VOC20[k] in FOCUS and nfocus[VOC20[k]] < 6:
                nfocus[VOC20[k]] += 1
                np.savez_compressed(out / f"panel_{VOC20[k]}_{iid}.npz", G=G.reshape(64, 64), sn=sn_.cpu().numpy().reshape(64, 64),
                                    sg=sg.cpu().numpy().reshape(64, 64), E=E.cpu().numpy().reshape(3, 64, 64), gt=(gt == k + 1))
        print(iid, flush=True)
    (out / f"rows_{si}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
