"""Run 125 (exploratory): on top of "ours + iSeg walk" (single prompt, gate, ERS), try gate placements, our own ideas, walk mixes.
True class list (both methods), raw 64x64 maps saved, decoders offline (xcs.py).
Variants (all start from the same passes):
  base     ERS(gated seed)                                   = run 124 winner
  g05/g2   seed gate power 0.5 / 2
  post1    ERS(gated seed) * gate                            post05: * gate^0.5
  ung+post ERS(ungated seed) * gate
  gwalk    ERS on a graph whose moves into pixel j are weighted by the class gate at j (walk stays in gated area)
  gall     gate consensus over all low-res modules (not 8+up16)
  comp     class competition in the gate: G_c * (G_c / max_k G_k)  (other present classes' gates suppress)
  sharp    seed^2 before ERS
  mixR     (ERS + R2) / 2
  bgseed   adds a background class: seed = 1 - max_c gate (decoded as a class, then dropped)
  n        no gate (reference)
"""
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
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method()
    KW = {k: O44.keyword("voc", k, Wm) for k in VOC20}; side_of = S92.side_of

    def up64(x, s):
        return F.interpolate(x.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0].reshape(-1)

    def cls_pass(img, word, key):
        rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, D.T, S92.PX)
        order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
        U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
        H = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}
        PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
        ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
        g = D.gates(fits, "ours", key, low, U, H)
        out_ = {}
        for gname, s_ in (("sel", [m for m in sel if m in g]), ("all", [m for m in low if m in g])):
            Gm = L76.consensus(g, s_, {m: side[m] for m in ms}, 64) if s_ else {}
            G64 = L76.consensus(g, s_, {"x": 64}, 64)["x"] if s_ else torch.ones(4096, device=R.DEV)
            for p in (0.5, 1.0, 2.0) if gname == "sel" else (1.0,):
                v = sum(up64(CA[m] * (Gm[m].clamp(0, 1) ** p if m in Gm else 1), side[m]) for m in ms) / len(ms)
                out_[f"seed_{gname}_{p}"] = S92.mm(v)
            out_[f"G_{gname}"] = G64
        out_["seed_n"] = S92.mm(sum(up64(CA[m], side[m]) for m in ms) / len(ms))
        with torch.no_grad():
            A2 = S92.graph(PQ[1:], 1.0).mean(0)
            Gr = S92.graph(PQ, float(c["tau"]))
        return out_, A2, Gr

    for n_, iid in enumerate(ids100()):
        o = out / f"{iid}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB"))
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        cls = [k for k in range(20) if (gt == k + 1).any()]
        res = {}
        info = []
        for k in cls:
            key, word = KW[VOC20[k]]; info.append(cls_pass(img, word, key))
        Gs = torch.stack([x[0]["G_sel"] for x in info]); Gmax = Gs.max(0).values
        with torch.no_grad():
            for j, (d, A2, Gr) in enumerate(info):
                sg = d["seed_sel_1.0"]; G = d["G_sel"]
                V = {}
                V["base"] = S92.mm(ers(A2, sg[None]))[0]
                V["g05"] = S92.mm(ers(A2, d["seed_sel_0.5"][None]))[0]
                V["g2"] = S92.mm(ers(A2, d["seed_sel_2.0"][None]))[0]
                V["post1"] = S92.mm(V["base"] * G); V["post05"] = S92.mm(V["base"] * G.sqrt())
                En = S92.mm(ers(A2, d["seed_n"][None]))[0]; V["n"] = En; V["ungpost"] = S92.mm(En * G)
                Ag = A2 * G[None, :]                                  # moves into pixel j weighted by gate_j
                V["gwalk"] = S92.mm(ers(Ag, sg[None]))[0]
                V["gwalk_n"] = S92.mm(ers(Ag, d["seed_n"][None]))[0]
                V["gall"] = S92.mm(ers(A2, d["seed_all_1.0"][None]))[0]
                Gc = G * (G / Gmax.clamp_min(1e-6))
                V["comp"] = S92.mm(ers(A2, S92.mm(d["seed_n"] * Gc)[None]))[0]
                V["comppost"] = S92.mm(V["base"] * (G / Gmax.clamp_min(1e-6)))
                V["sharp"] = S92.mm(ers(A2, (sg ** 2)[None]))[0]
                R2 = S92.r2(Gr, sg[None], float(c["alpha"]))[0]; V["R2"] = R2; V["mixR"] = S92.mm((V["base"] + R2) / 2)
                V["E4"] = S92.mm(ers(A2, sg[None], 4))[0]
                for k_, v in V.items():
                    res.setdefault(k_, []).append(v.half().cpu().numpy())
            bg = S92.mm(1 - Gmax); A2 = info[0][1]
            res["_bgE"] = [S92.mm(ers(A2, bg[None]))[0].half().cpu().numpy()]
        np.savez_compressed(o, cls=np.array(cls), **{k_: np.stack(v) for k_, v in res.items()})
        del info; torch.cuda.empty_cache()
        print(iid, [VOC20[k] for k in cls], f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
