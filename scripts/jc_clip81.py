#!/usr/bin/env python3
"""Run 81 CLIP stage (env clipseg): NACLIP / SCLIP dense patch features and word seeds (runs/81_clip_seed_gate/PLAN.md).

Fixed read-out for both backbones (not the released slide / multi-class inference): the photo resized to 448 x 448, one
forward pass of the repo's modified ViT-B/16 (NACLIP: arch 'reduced', attention 'naclip', Gaussian std 5; SCLIP: csa=True),
patch tokens l2-normalised (28 x 28 x 512); the word's text embedding = the repo's ImageNet-template mean (as its segmentor).
Seed = cosine of each patch to the word's embedding.

prof --bb B [--shard k --num-shards n]  run 42's 1,600 profile photos -> <W>/<B>/dump/<id>.npz
     o / ko: sum and count of the top 5% patches by the photo's own class word; n_<ci>: top 1% patches by each negative word
seed --bb B                              dev81 items -> <W>/<B>/seed/<id>.npz (s: seed [784], f: patch features [784, 512] fp16)
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W = Path(os.environ.get("LAB81_WORK", "/home/shafa/sg_comp/jc_lab81"))
PX = 448
MEAN, STD = [122.771, 116.746, 104.094], [68.501, 66.632, 70.323]


def model(bb):
    import torch
    repo = ROOT / "other repositories" / bb
    sys.path.insert(0, str(repo))
    import clip
    from prompts.imagenet_template import openai_imagenet_template as TPL
    net, _ = clip.load("ViT-B/16", device="cuda", jit=False); net.eval()
    if bb == "naclip":
        net.visual.set_params("reduced", "naclip", 5.0)
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1); std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)

    @torch.no_grad()
    def text(w):
        f = net.encode_text(clip.tokenize([t(w) for t in TPL]).cuda()); f = f / f.norm(dim=-1, keepdim=True)
        f = f.mean(0); return (f / f.norm()).float()

    @torch.no_grad()
    def feats(path):
        from PIL import Image
        im = Image.open(path).convert("RGB").resize((PX, PX), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float().cuda()
        x = (x - mean) / std
        f = net.encode_image(x, return_all=True, csa=True) if bb == "sclip" else net.encode_image(x, return_all=True)
        f = f[0, 1:].float(); f = f / f.norm(dim=-1, keepdim=True)
        assert f.shape[0] == (PX // 16) ** 2, f.shape
        return f
    return text, feats


def prof(a):
    import torch
    Wd = json.loads((W / "words.json").read_text()); cls80 = list(Wd["cls80"]); Pj = json.loads(Path(Wd["prof"]).read_text())
    text, feats = model(a.bb); T = {c: text(w) for c, w in Wd["cls80"].items()}
    out = W / a.bb / "dump"; out.mkdir(parents=True, exist_ok=True)
    for it in Pj["items"][a.shard::a.num_shards][: a.limit or None]:
        o = out / f"{it['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); f = feats(Path(Wd["coco"]) / it["path"]); N = f.shape[0]
        ko, kn = max(1, round(Wd["top_obj"] * N)), max(1, round(Wd["top_spur"] * N))
        d = {"cls": it["cls"], "rank": it["rank"], "ko": ko, "o": f[(f @ T[it["cls"]]).topk(ko).indices].sum(0).cpu().numpy().astype(np.float32)}
        for w in it["negw"]:
            d[f"n_{cls80.index(w):02d}"] = f[(f @ T[w]).topk(kn).indices].cpu().numpy().astype(np.float16)
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[clip81:{a.bb}:prof] {it['id']} {it['cls']} neg {len(it['negw'])} {time.perf_counter() - t0:.2f}s", flush=True)


def seed(a):
    Wd = json.loads((W / "words.json").read_text()); X = json.loads((W / "dev81" / "items.json").read_text())
    text, feats = model(a.bb); out = W / a.bb / "seed"; out.mkdir(parents=True, exist_ok=True)
    for x in X[: a.limit or None]:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        key, word = Wd["items"][x["id"]]; f = feats(ROOT / x["path"]); s = f @ text(word)
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, s=s.cpu().numpy().astype(np.float32), f=f.cpu().numpy().astype(np.float16), word=word, key=key); os.replace(tmp, o)
    print(f"[clip81:{a.bb}:seed] {len(X[: a.limit or None])} items", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prof", "seed"):
        p = sp.add_parser(c); p.add_argument("--bb", required=True, choices=["naclip", "sclip"]); p.add_argument("--limit", type=int, default=0)
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    {"prof": prof, "seed": seed}[a.cmd](a)
