"""Run 132c: joint-prompt seed (jseed) x multi-scale (512 + 768), and their parts, for the fresh-set test.
jseed: class column read from "a photograph of w1 and ... and background" (shared softmax), gated by the word's own
single-prompt gate (8+up16 consensus), walked with iSeg's walk on the single-prompt graph. bg = walk of (1 - max gate)."""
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
    from src.segmentation.attention_aggregation import find_token_subsequence
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method(); side0 = S92.side_of
    KW = {k: O44.keyword("voc", k, Wm) for k in VOC20}
    to64 = lambda v: S92.mm(F.interpolate(v.reshape(1, 1, math.isqrt(v.numel()), -1), size=(64, 64), mode="area").reshape(-1))

    def toks(prompt, word):
        ids = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
        return list(find_token_subsequence(ids, pipe.tokenizer(word, add_special_tokens=False)["input_ids"]))

    def scale(img, kws, px):
        g_ = px // 8; side_of = lambda m: side0(m) * px // 512
        up = lambda x, s: F.interpolate(x.reshape(1, 1, s, s), size=(g_, g_), mode="bilinear", align_corners=False)[0, 0].reshape(-1)
        out_ = []
        for key, word in kws:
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
            out_.append([seed, G, A2, Gm, ms, side])
        words = [w for _, w in kws]; prompt = "a photograph of " + " and ".join(words) + " and background"
        TK = [toks(prompt, w) for w in words]
        rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, prompt, words[0], 100, px)
        with torch.no_grad():
            pe, _ = pipe.encode_prompt(prompt=prompt, device=R.DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            for j, x in enumerate(out_):
                Gm, ms, side = x[3], x[4], x[5]; v = 0
                for m in ms:
                    mod = pipe.unet.get_submodule(m); k = mod.to_k(pe.float())[0].view(77, mod.heads, -1).transpose(0, 1).float()
                    col = (rec.q[m] @ k.transpose(-1, -2) * rec.scale[m]).softmax(-1).mean(0)[:, TK[j]].mean(-1)
                    v = v + up(col * (Gm[m].clamp(0, 1) if m in Gm else 1), side[m])
                x.append(S92.mm(v / len(ms)))
        rec.clear()
        with torch.no_grad():
            Gmax = torch.stack([x[1] for x in out_]).max(0).values; bg = to64(S92.mm(ers(out_[0][2], S92.mm(1 - Gmax)[None]))[0])
            base = torch.stack([to64(S92.mm(ers(x[2], x[0][None]))[0]) for x in out_] + [bg])
            js = torch.stack([to64(S92.mm(ers(x[2], x[6][None]))[0]) for x in out_] + [bg])
        return base, js

    for n_, iid in enumerate(ids100()):
        o = out / f"{iid}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB"))
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        cls = [k for k in range(20) if (gt == k + 1).any()]; kws = [KW[VOC20[k]] for k in cls]; res = {}
        b5, j5 = scale(img, kws, 512); torch.cuda.empty_cache(); b7, j7 = scale(img, kws, 768); torch.cuda.empty_cache()
        avg = lambda x, y: torch.stack([S92.mm(v) for v in x + y])
        for nm, M in (("base", b5), ("jseed", j5), ("base768", b7), ("jseed768", j7), ("ms", avg(b5, b7)), ("jseed_ms", avg(j5, j7))):
            res[nm] = M[:-1].half().cpu().numpy(); res["_bg_" + nm] = M[-1:].half().cpu().numpy()
        np.savez_compressed(o, cls=np.array(cls), **res)
        print(iid, [VOC20[k] for k in cls], f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
