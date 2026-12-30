"""Run 132 (exploratory): shared-attention ideas on top of gate + iSeg walk + background class (true class list).
Per image: one single-word pass per class (ours: gate, seed, graph) + one joint pass
"a photograph of w1 and w2 ... and background" (all words share one cross-attention softmax).
  base       E(gated single seed); bg = E(1 - max gate)
  rel05/rel1 gated single seed x (joint share r_c)^b, r_c = CA_c / (sum_k CA_k + CA_bg) in the joint pass
  jseed      joint-pass CA column x single-pass gate (seed from the joint prompt)
  Ajoint     base seeds walked on the joint pass's graph
  bgtok      bg = E(joint "background" token map)         bgmix  bg = mean(E(1 - max gate), E(bg token))
  wg         E(seed) x E(gate) (walked gate as a soft mask)
bg maps stored per variant as _bg_<v>."""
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
    from src.segmentation.attention_aggregation import find_token_subsequence
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method(); side_of = S92.side_of
    KW = {k: O44.keyword("voc", k, Wm) for k in VOC20}
    up64 = lambda x, s: F.interpolate(x.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0].reshape(-1)

    def toks(prompt, word):
        ids = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
        return list(find_token_subsequence(ids, pipe.tokenizer(word, add_special_tokens=False)["input_ids"]))

    def single(img, key, word):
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
        return seed, G64, A2, Gm, ms, side

    def joint(img, words):
        prompt = "a photograph of " + " and ".join(words) + " and background"
        TK = [toks(prompt, w) for w in words] + [toks(prompt, "background")]
        rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, prompt, words[0], 100, S92.PX)
        order = list(rec.ca_order); side = {m: side_of(m) for m in order}
        with torch.no_grad():
            pe, _ = pipe.encode_prompt(prompt=prompt, device=R.DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            cols = {}
            for m in order:
                mod = pipe.unet.get_submodule(m); ctx = pe.float()
                k = mod.to_k(ctx)[0].view(77, mod.heads, -1).transpose(0, 1).float()
                Pm = (rec.q[m] @ k.transpose(-1, -2) * rec.scale[m]).softmax(-1).mean(0)
                cols[m] = torch.stack([Pm[:, t].mean(-1) for t in TK])     # [K+1, N]
            PQ = [rec.pair_qk[m] for m in S93.L_UP3]; A2 = S92.graph(PQ[1:], 1.0).mean(0)
        rec.clear()
        return cols, A2, side

    W = lambda A, s: S92.mm(ers(A, s[None]))[0]
    for n_, iid in enumerate(ids100()):
        o = out / f"{iid}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB"))
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        cls = [k for k in range(20) if (gt == k + 1).any()]; K = len(cls)
        Sg = [single(img, *KW[VOC20[k]]) for k in cls]
        cols, Aj, side = joint(img, [KW[VOC20[k]][1] for k in cls])
        ms = Sg[0][4]
        J = torch.stack([S92.mm(sum(up64(cols[m][j], side[m]) for m in ms) / len(ms)) for j in range(K + 1)])   # joint maps [K+1, 4096]
        Jraw = torch.stack([sum(up64(cols[m][j], side[m]) for m in ms) / len(ms) for j in range(K + 1)])
        r = Jraw / Jraw.sum(0, keepdim=True).clamp_min(1e-12)                                                     # share of attention
        res = {}

        def put(name, maps, bg):
            res[name] = np.stack([m.half().cpu().numpy() for m in maps]); res["_bg_" + name] = bg.half().cpu().numpy()[None]

        with torch.no_grad():
            Gmax = torch.stack([x[1] for x in Sg]).max(0).values; A0 = Sg[0][2]
            bgG = W(A0, S92.mm(1 - Gmax)); bgT = W(A0, J[K]); bgM = S92.mm(bgG + bgT)
            base = [W(Sg[j][2], Sg[j][0]) for j in range(K)]
            put("base", base, bgG); put("bgtok", base, bgT); put("bgmix", base, bgM)
            for b in (0.5, 1.0):
                put(f"rel{b}", [W(Sg[j][2], S92.mm(Sg[j][0] * r[j] ** b)) for j in range(K)], bgG)
            js = []
            for j in range(K):
                Gm, side_ = Sg[j][3], Sg[j][5]
                js.append(S92.mm(sum(up64(cols[m][j] * (Gm[m].clamp(0, 1) if m in Gm else 1), side_[m]) for m in ms) / len(ms)))
            put("jseed", [W(Sg[j][2], js[j]) for j in range(K)], bgG)
            put("Ajoint", [W(Aj, Sg[j][0]) for j in range(K)], W(Aj, S92.mm(1 - Gmax)))
            put("wg", [S92.mm(base[j] * W(Sg[j][2], Sg[j][1])) for j in range(K)], bgG)
            put("rel05_bgmix", [W(Sg[j][2], S92.mm(Sg[j][0] * r[j] ** 0.5)) for j in range(K)], bgM)
        np.savez_compressed(o, cls=np.array(cls), **res)
        torch.cuda.empty_cache()
        print(iid, [VOC20[k] for k in cls], f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
