"""Run 124 (exploratory): iSeg's components inside our SD 1.5 pipeline, true class list given to both, gate kept.

Per image, for the GT class list, passes:
  S    "A photograph of a {word}", one pass per class (ours)
  J0   iSeg-style joint prompt "a photograph of w1 and w2 ..."             (one pass; classes compete in the CA softmax)
  Jb   J0 + " and other object and background, <iSeg VOC background words>"
  JbE  Jb with the class-token embeddings x1.6 (iSeg's cross-attention enhancement)
For every pass and class, the factorial
  layers  o = ours (mean of r8-16-64 modules, min-max)     i = iSeg (16: 0.7, 32: 0.3, each map sum-normalised)
  cluster 0 / c = iSeg's KL k-means clustering of the full token distribution (32 seeds), seed averaged in each cluster
  gate    n / g = our gate (head MK4, 8+up16 consensus)
  walk    R = ours (R2 on tau 0.8 graph)                   E = iSeg's entropy-reduced self-attention walk (8 iter, ent 0.015)
-> raw 64x64 maps saved; decoding (threshold / iSeg background rule / guided filter) is done offline.
Ground truth is used only to give the class list (as instructed: both methods get the true list) and for scoring.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from voc_mc import ids100, VOC

BG = "ground, land, grass, tree, building, wall, sky, lake, water"


def kl_dis(anchor, attn):
    import torch
    anchor, attn = anchor.half() + 1e-5, attn.half() + 1e-5
    anchor, attn = anchor.unsqueeze(-2), attn.unsqueeze(-3)
    q = torch.log(anchor) - torch.log(attn)
    return torch.sum(anchor * q, -1) * 0.5 - torch.sum(attn * q, -1) * 0.5


def dfc(x, ncl=32, stages=20, fs=64):
    """iSeg DFC_KL: x [C, 64, 64] -> cluster id per pixel [4096]"""
    import torch
    g = torch.arange(0, fs, fs // int(ncl ** 0.5), device=x.device)[None].long(); g = (g.T * fs + g).flatten()
    x = x.flatten(-2, -1).T; x = torch.where(x == 0, torch.full_like(x, 1e-6), x)
    proto = x[g]
    for _ in range(stages):
        cl = kl_dis(proto, x).min(0).indices; idx = cl.unique()
        proto = torch.stack([x[cl == d].mean(0) for d in idx])
    _, inv = cl.unique(return_inverse=True)
    return inv


def ers(A, S, it=8, ent=0.015):  # noqa
    """iSeg's self-ERS walk. A [4096 q, 4096 k] attention probs; S [B, 4096] seeds -> [B, 4096]"""
    import torch
    T = A.T.clone(); T /= T.amax(-2, keepdim=True)
    T += torch.where(T == 0, torch.zeros_like(T), ent * torch.log10(math.e * T.clamp_min(1e-30))); T = T.clamp_min(0)
    T /= T.sum(-1, keepdim=True)
    x = S.T.float(); x = x - x.amin(0, keepdim=True); x = x / x.sum(0, keepdim=True).clamp_min(1e-12)
    for _ in range(it):
        x = T @ x; x = x - x.amin(0, keepdim=True); x = x / x.sum(0, keepdim=True).clamp_min(1e-12)
    return x.T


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
    from src.segmentation.attention_aggregation import find_token_subsequence
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method()
    KW = {k: O44.keyword("voc", k, Wm) for k in VOC20}
    side_of = S92.side_of; enc0 = pipe.encode_prompt; ENH = {"on": None}

    def enc(*args, **kw):
        pe, ne = enc0(*args, **kw)
        if ENH["on"]:
            pe = pe.clone(); pe[:, ENH["on"]] *= 1.6
        return pe, ne
    pipe.encode_prompt = enc

    def toks(prompt, word):
        ids = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
        return list(find_token_subsequence(ids, pipe.tokenizer(word, add_special_tokens=False)["input_ids"]))

    def run_pass(img, prompt, words, keys, enh):
        """one forward pass -> {variant: [K, 4096]} for the classes `words` read from this prompt"""
        TK = [toks(prompt, w) for w in words]
        ENH["on"] = sorted(t for tk in TK for t in tk) if enh else None
        rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, prompt, words[0], D.T, S92.PX)
        order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
        U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
        H = {m: rec.q[m].shape[0] for m in low}
        with torch.no_grad():
            pe, _ = pipe.encode_prompt(prompt=prompt, device=R.DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            P = {}
            for m in order:                                         # full token distribution, mean over heads [N, 77]
                mod = pipe.unet.get_submodule(m); ctx = pe.float()
                if getattr(mod, "norm_cross", None):
                    ctx = mod.norm_encoder_hidden_states(ctx)
                k = mod.to_k(ctx)[0]; hd = mod.heads; k = k.view(77, hd, -1).transpose(0, 1).float()
                P[m] = (rec.q[m] @ k.transpose(-1, -2) * rec.scale[m]).softmax(-1).mean(0)
            PQ = [rec.pair_qk[m] for m in S93.L_UP3]
        rec.clear()
        ms_o = [m for m in order if side[m] in S92.res_set(c["fam"])]; ms_i = [m for m in order if side[m] in (16, 32)]
        sel = S4.sel_modules(c["src"], low); WI = {16: 0.7, 32: 0.3}
        # clusters from the full token distribution (iSeg's DFC input: 16/32 weighted, per-token sum-normalised)
        X = 0
        for m in ms_i:
            v = P[m].T.reshape(77, side[m], side[m]); v = v / v.sum((-2, -1), keepdim=True)
            X = X + WI[side[m]] * F.interpolate(v[None], size=(64, 64), mode="bilinear", align_corners=False)[0]
        cl = dfc(X); ncl = int(cl.max()) + 1; oh = F.one_hot(cl, ncl).float(); cnt = oh.sum(0)
        seeds = {}
        for j, (w, key) in enumerate(zip(words, keys)):
            g = D.gates(fits, "ours", key, low, U, H); s_ = [m for m in sel if m in g]
            for gname in ("g",):
                for lname, ms in (("o", ms_o),):
                    Gm = L76.consensus(g, s_, {m: side[m] for m in ms}, 64) if (s_ and gname == "g") else {}
                    v = 0
                    for m in ms:
                        col = P[m][:, TK[j]].mean(-1)
                        if m in Gm:
                            col = col * Gm[m].clamp(0, 1) ** float(c["gamma"])
                        if lname == "i":
                            col = WI[side[m]] * col / col.sum().clamp_min(1e-12)
                        v = v + F.interpolate(col.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                    v = v.reshape(-1)
                    v = S92.mm(v / len(ms)) if lname == "o" else S92.mm(v)
                    seeds[(gname, lname, "0", j)] = v
                    seeds[(gname, lname, "c", j)] = S92.mm((oh @ ((oh.T @ v) / cnt.clamp_min(1))))
        keysl = sorted(seeds); S = torch.stack([seeds[k_] for k_ in keysl])
        with torch.no_grad():
            Gr = S92.graph(PQ, float(c["tau"])); W = {"R": S92.r2(Gr, S, float(c["alpha"]))}
            Gm8 = Gr.mean(0); del Gr
            A2 = S92.graph(PQ[1:], 1.0).mean(0); A3 = S92.graph(PQ, 1.0).mean(0)
            for it in (4, 8, 16, 32):
                for ent in (0.0, 0.015, 0.05):
                    W[f"E{it}_{ent}"] = S92.mm(ers(A2, S, it, ent))
            W["E8a3"] = S92.mm(ers(A3, S)); W["E8g8"] = S92.mm(ers(Gm8, S))
            x = W["E8_0.015"]                                         # ERS with our re-seeding (2 rounds at 0.55)
            for _ in range(2):
                x = S92.mm(ers(A2, torch.maximum(S, (x >= 0.55).float())))
            W["Ers"] = x
            W["RE"] = S92.mm(ers(A2, W["R"]))                         # our walk, then iSeg's
            W["ER"] = S92.r2(S92.graph(PQ, float(c["tau"])), W["E8_0.015"], float(c["alpha"]))
            del A2, A3, Gm8
        res = {}
        for i, (gname, lname, cname, j) in enumerate(keysl):
            for wname, M in W.items():
                res.setdefault(f"{gname}{lname}{cname}-{wname}", [None] * len(words))[j] = M[i].half().cpu().numpy()
        torch.cuda.empty_cache()
        return {k_: np.stack(v) for k_, v in res.items()}

    for n_, iid in enumerate(ids100()):
        o = out / f"{iid}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB"))
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        cls = [k for k in range(20) if (gt == k + 1).any()]; words = [KW[VOC20[k]][1] for k in cls]; keys = [KW[VOC20[k]][0] for k in cls]
        save = {"cls": np.array(cls)}
        for j in range(len(cls)):
            r = run_pass(img, f"A photograph of a {words[j]}", [words[j]], [keys[j]], False)
            for k_, v in r.items():
                save.setdefault(f"S_{k_}", []).append(v[0])
        save = {k_: (np.stack(v) if isinstance(v, list) else v) for k_, v in save.items()}
        J0 = "a photograph of " + " and ".join(words); Jb = J0 + " and other object and background, " + BG
        for pname, prompt, enh in (("JbE", Jb, True),):
            for k_, v in run_pass(img, prompt, words, keys, enh).items():
                save[f"{pname}_{k_}"] = v
        np.savez_compressed(o, **save)
        print(iid, [VOC20[k] for k in cls], f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
