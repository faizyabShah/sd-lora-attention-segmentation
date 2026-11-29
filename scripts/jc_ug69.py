#!/usr/bin/env python3
"""Run 69 lab 28 (exploratory, BOTH domains): one graph recipe for both domains. Today the generated graph is the mean of
33 decoder self-attention maps recorded during generation (3 layers x denoising steps 10-20, mid-trajectory), while the
real graph is the same 3 layers from ONE pass over the noised photo at t = 100. Here every image - real photo or
generated image - gets the real-photo recipe: VAE-encode, noise to t, one UNet pass with "A photograph of a <word>",
graph = mean over the 3 layers of softmax(qk^T / (0.6 sqrt d)) per head. Seed and gate are left as stored (only the
graph changes). t in (100, 300, 500, 700) and TM = mean of the four graphs. Read-outs per graph: D1 (one walk), R2
(re-seeding), R2g (+ guided filter).
usage: python scripts/jc_ug69.py {real|gen} SHARD NSHARD [LIMIT]   (LAB_OUT, default tmp/r69)"""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "runs/65_both_explore"))
UP = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
TS = (100, 300, 500, 700)
GENW = {"pottedplant": "potted plant", "diningtable": "dining table", "tvmonitor": "tv monitor", "aeroplane": "aeroplane"}


def main(domain, shard, nshard, limit=0):
    import torch, torch.nn.functional as F
    import jc_ours44 as O44
    import jc_realvoc as RV
    from lab59_lib import load_dev
    from lib65 import run, walk, reseed, full, mmt
    from lab13 import gf
    from src.segmentation.attention_aggregation import find_token_subsequence
    R, DEV = O44.R, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map(); tok = pipe.tokenizer
    X = {x["id"]: x for x in load_dev()} if domain == "real" else {}

    def graph_at(img, word, t):
        prompt = f"A photograph of a {word}"
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(DEV) / 127.5 - 1
        x = F.interpolate(x, size=(RV.PX, RV.PX), mode="bicubic", align_corners=False).clamp(-1, 1)
        z0 = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
        eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(RV.NOISE_SEED)).to(DEV, z0.dtype)
        ac = pipe.scheduler.alphas_cumprod.to(DEV); zt = ac[t].sqrt() * z0 + (1 - ac[t]).sqrt() * eps
        pe, _ = pipe.encode_prompt(prompt=prompt, device=DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
        ids = tok(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
        rec.target = find_token_subsequence(ids, tok(word, add_special_tokens=False)["input_ids"]); rec.clear()
        pipe.unet(zt, torch.tensor(t, device=DEV), encoder_hidden_states=pe.float(), return_dict=False)
        G = 0
        for m in UP:
            q, k = (v.float() for v in rec.pair_qk[m])
            G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (0.6 * math.sqrt(q.shape[-1])), -1) / 3
        rec.clear(); return G

    def fn(o):
        sh = o.t.shape
        if domain == "real":
            x = X[o.id]; word = O44.keyword(x["col"], x["name"], Wm)[1]
        else:
            word = GENW.get(o.key[1], o.key[1])
        img = o.img if o.img.dtype == np.uint8 else np.clip(o.img * (255 if o.img.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
        out = {"R2g": gf(full(reseed(o.G, o.s), sh), o.img, 0.02, 1e-3)}; Gs = {}
        for t in TS:
            Gs[t] = graph_at(img, word, t)
        Gs["M"] = sum(Gs[t] for t in TS) / len(TS)
        for t, G in Gs.items():
            nm = f"T{t}"; r2 = reseed(G, o.s)
            out[f"{nm} D1"] = full(walk(G, o.s), sh); out[f"{nm} R2"] = full(r2, sh); out[f"{nm} R2g"] = gf(full(r2, sh), o.img, 0.02, 1e-3)
        del Gs; torch.cuda.empty_cache()
        return out

    run("lab28", fn, domain, shard, nshard, limit)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
