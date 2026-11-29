#!/usr/bin/env python3
"""Run 54: iterative lab on 80 benchmark-domain photos (VOC / Context / COCO train), one confirmation on 80 fresh
photos (runs/54_lab/PREREG.md; env trdp).

items   (CPU) --set dev|conf   -> <W>/<set>/items.json, masks/<id>.npz (truth, ignore, other)
capture (GPU) --set dev|conf [--shard k --num-shards n] -> <W>/<set>/dump/<id>.pt
Each dump is one pass of run 44's method (word, profiles, MK4-LR gate at gamma 1) with the raw attention:
  ca77  {module: [n, 77]} head-mean cross-attention probabilities (all tokens);  cah {module: [heads, n]} target
  q     {module: [heads, n, d]} cross-attention queries;  ga / gM {module: [n]} MK4-LR / MK4 gates (None: no profile)
  qk    {16, 32, 64: (q, k)} hierarchy self-attention;  pair {attn1 name: (q, k)} the 11 paired self-attention modules
  tg    target token positions; ids; prompt, key, word;  ref {uL|V0, uL|RWR} maps for checks
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from jc_real44 import WORK as W44, VOC20, CTX59, VOC_SEG, VOC_JPG, CTX_SEG, CTX_VAL  # noqa: E402

CACHE = W44.parent
W = Path(os.environ.get("LAB54_WORK", str(CACHE / "jc_lab54")))
NPH = {"voc": 27, "context": 27, "coco": 26}
MIN_AREA, SMALL, SEED = 0.01, 0.05, 54
VOC_TRAIN = ROOT / "datasets/voc2012/VOCdevkit/VOC2012/ImageSets/Segmentation/train.txt"
TAU, ALPHA, NIT = 0.6, 0.95, 60


def excluded():
    I = json.loads((W44 / "items.json").read_text())
    ex = {"pascal": {str(x["img"]) for s in ("voc", "context") for x in I[s]}, "coco": set()}
    ex["coco"] |= {int(x["img"]) for x in I["coco"]}
    ex["coco"] |= {int(x["img"]) for x in json.loads((CACHE / "jc_ov42/items_prof.json").read_text())["items"]}
    ex["coco"] |= {int(x["img"]) for x in json.loads((W44 / "ours/items_prof44.json").read_text())["jobs"]}
    ex["coco"] |= set(json.loads((CACHE / "jc_diag49/fit40_photos.json").read_text()))
    for f in ("jc_gate51/r0/items.json", "jc_iseg50/r0/items.json", "jc_lab52/dev/items.json", "jc_lab52/conf/items.json",
              "jc_diag49/r0/items.json", "jc_diag49/r1/items.json"):
        if (CACHE / f).exists():
            ex["coco"] |= {int(x["img"]) for x in json.loads((CACHE / f).read_text())}
    return ex


def pascal_items(col, pid, md):
    from PIL import Image
    g = np.asarray(Image.open((VOC_SEG if col == "voc" else CTX_SEG) / f"{pid}.png")).astype(np.int64)
    names = VOC20 if col == "voc" else CTX59; v = g != 255; out = []
    for i in np.unique(g):
        i = int(i)
        if not 0 < i <= len(names):
            continue
        t = g == i; ar = float(t[v].sum() / g.size)
        if ar < MIN_AREA:
            continue
        iid = f"{col}_{pid}_{i:02d}"
        np.savez_compressed(md / f"{iid}.npz", truth=t, ignore=~v, other=v & (g > 0) & ~t)
        out.append({"id": iid, "img": f"{col}:{pid}", "path": str((VOC_JPG / f"{pid}.jpg").relative_to(ROOT)), "col": col,
                    "name": names[i - 1], "cls": f"{col}:{names[i - 1]}", "area": ar})
    return out


def coco_items(i, im, anns, md, C40, C2V, CLS80):
    h, w = im["height"], im["width"]; truth, crowd = {}, {}
    for nm, an in anns:
        m = C40.rasterize(an["segmentation"], h, w); d = crowd if an["iscrowd"] else truth
        d[nm] = d.get(nm, np.zeros((h, w), bool)) | m
    allobj = np.zeros((h, w), bool)
    for t in truth.values():
        allobj |= t
    out = []
    for c in sorted(truth):
        t = truth[c]
        if t.mean() < MIN_AREA:
            continue
        ign = crowd.get(c, np.zeros((h, w), bool)) & ~t; iid = f"coco_{i:012d}_{CLS80.index(c) + 1:02d}"
        np.savez_compressed(md / f"{iid}.npz", truth=t, ignore=ign, other=allobj & ~t & ~ign)
        out.append({"id": iid, "img": f"coco:{i}", "path": f"datasets/coco2017/train2017/{im['file_name']}", "col": "coco",
                    "name": c, "cls": f"coco:{c}", "area": float(t.mean())})
    return out


def items(a):
    import jc_ov42 as O
    ex = excluded(); md = W / a.set / "masks"; md.mkdir(parents=True, exist_ok=True); X = []; info = {}
    taken = set()
    prev = {"conf": ["dev"], "conf2": ["dev", "conf"], "conf3": ["dev", "conf", "conf2"], "conf4": ["dev", "conf", "conf2", "conf3"]}.get(a.set, [])   # later sets continue after earlier ones
    for p in prev:
        taken |= {x["img"].split(":", 1)[1] for x in json.loads((W / p / "items.json").read_text())}
    # VOC train (segmentation list)
    vt = sorted(l.strip() for l in open(VOC_TRAIN) if l.strip()); random.Random(SEED).shuffle(vt)
    ctx_val = {l.strip() for l in open(CTX_VAL) if l.strip()}
    ct = sorted(p.stem for p in CTX_SEG.glob("*.png") if p.stem not in ctx_val); random.Random(SEED + 1).shuffle(ct)
    pas_all = set(vt) | set(ct)
    voc_dev_conf = set(vt[:400])            # VOC photos that the VOC column may use are never used by Context
    for col, pool in (("voc", vt), ("context", [p for p in ct if p not in voc_dev_conf])):
        n = 0; k = 0
        while n < NPH[col]:
            pid = pool[k]; k += 1
            if pid in ex["pascal"] or pid in taken:
                continue
            assert pid in pas_all
            L = pascal_items(col, pid, md)
            if L:
                X += L; n += 1; taken.add(pid)
        info[col] = k
    d = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
    cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
    by = defaultdict(list)
    for an in d["annotations"]:
        by[an["image_id"]].append((cat[an["category_id"]], an))
    pool = sorted(by); random.Random(SEED + 2).shuffle(pool); n = 0; k = 0
    while n < NPH["coco"]:
        i = pool[k]; k += 1
        if i in ex["coco"] or str(i) in taken:
            continue
        L = coco_items(i, imgs[i], by[i], md, O.C40, O.C2V, O.CLS80)
        if L:
            X += L; n += 1; taken.add(str(i))
    info["coco"] = k
    (W / a.set / "items.json").write_text(json.dumps(X, indent=0))
    for col in NPH:
        L = [x for x in X if x["col"] == col]
        print(f"{a.set} {col}: {len({x['img'] for x in L})} photos, {len(L)} items ({sum(x['area'] < SMALL for x in L)} small), "
              f"{len({x['name'] for x in L})} classes; pool positions scanned {info[col]}", flush=True)


def half(t):
    if isinstance(t, (tuple, list)):
        return type(t)(half(v) for v in t)
    if isinstance(t, dict):
        return {k: half(v) for k, v in t.items()}
    return t.detach().half().cpu() if hasattr(t, "detach") else t


def capture(a):
    import torch
    from PIL import Image
    import jc_ours44 as O44
    from src.segmentation.sg25_sa import _attention, _apply
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map(); tok = pipe.tokenizer
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"]
    PC = M.to_dev({"mo": {**P42["mo"], **P44["mo"]}, "neg": {**P42["neg"], **P44["neg"]}})   # Context words
    PO = M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})                         # VOC / COCO (as run 44)
    X = json.loads((W / a.set / "items.json").read_text())[a.shard::a.num_shards]
    if a.limit:
        X = X[:a.limit]
    od = W / a.set / "dump"; od.mkdir(parents=True, exist_ok=True)
    w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=DEV); t_all = time.perf_counter(); n = 0
    with torch.no_grad():
        for x in X:
            o = od / f"{x['id']}.pt"
            if o.exists():
                continue
            t0 = time.perf_counter(); col = x["col"]; key, word = O44.keyword(col, x["name"], Wm); P = PC if col == "context" else PO
            prompt = f"A photograph of a {word}"
            R.one_pass(pipe, rec, np.asarray(Image.open(ROOT / x["path"]).convert("RGB")), prompt, word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            B = {"M": base, "L": G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}}
            gL = R37.powered(B["L"], Q, 1.0) if base else None; gM = R37.powered(B["M"], Q, 1.0) if base else None
            pe, _ = pipe.encode_prompt(prompt=prompt, device=DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            ids = tok(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]; tg = list(rec.target)
            ca77, cah = {}, {}
            for m in rec.ca_order:
                mod = pipe.unet.get_submodule(m); q = rec.q[m]; hd, nq, dd = q.shape
                k = mod.to_k(pe.float())[0].view(77, hd, dd).transpose(0, 1)
                p = (q @ k.transpose(-1, -2) * rec.scale[m]).softmax(-1)
                ca77[m] = p.mean(0); cah[m] = p[..., tg].mean(-1)
                dc = float((ca77[m][:, tg].mean(-1) - rec.ca[m]).abs().max()); assert dc < 1e-4, (m, dc)
            H64 = _attention(rec.grid_qk[64], 64); s = R.make_seed(rec, w_u, gL)
            v0 = _apply(H64, _apply(H64, s.float().reshape(-1))).mean(0).reshape(64, 64)
            q6, k6 = (t.float() for t in rec.grid_qk[64])
            Ht = torch.softmax(torch.bmm(q6, k6.transpose(1, 2)) / (TAU * math.sqrt(q6.shape[-1])), -1)
            y = s.float().reshape(1, -1).expand(Ht.shape[0], -1).contiguous(); r = torch.zeros_like(y)
            for i in range(1, NIT + 1):
                y = torch.bmm(Ht, y.unsqueeze(-1)).squeeze(-1); r += ALPHA ** i * y
            d = {"ca77": half(ca77), "cah": half(cah), "q": half(dict(rec.q)), "order": list(rec.ca_order),
                 "ga": half(gL), "gM": half(gM), "qk": half(dict(rec.grid_qk)), "pair": half(dict(rec.pair_qk)),
                 "tg": tg, "ids": ids, "prompt": prompt, "key": key, "word": word, "miss": len(Q) - len(base),
                 "ref": half({"uL|seed": s, "uL|V0": v0, "uL|RWR": r.mean(0).reshape(64, 64)})}
            tmp = o.with_suffix(".tmp"); torch.save(d, tmp); os.replace(tmp, o); n += 1
            print(f"[lab54:{a.set}] {x['id']} {x['name']} -> {word!r} miss {len(Q) - len(base)} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); del H64, Ht; torch.cuda.empty_cache()
    print(f"[lab54:{a.set}] done: {n} items in {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


AUGS = {"n1": (1, False), "n2": (2, False), "flip": (0, True)}


def capture_aug(a):
    """Lab addition (exploratory, after lab 10): extra passes per item, noise seeds 1, 2 and a horizontally flipped photo
    (noise 0). Saves target CA, both gates and the 3 decoder 64 x 64 attn1 q/k, in the pass's own frame
    (flip back after propagation). -> <W>/<set>/aug/<id>.pt"""
    import torch
    from PIL import Image
    import jc_ours44 as O44
    R, R37, G36, M = O44.R, O44.R37, O44.G36, O44.M
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"]
    PC = M.to_dev({"mo": {**P42["mo"], **P44["mo"]}, "neg": {**P42["neg"], **P44["neg"]}})
    PO = M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})
    UP = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
    X = json.loads((W / a.set / "items.json").read_text())[a.shard::a.num_shards]
    if a.limit:
        X = X[:a.limit]
    od = W / a.set / "aug"; od.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for x in X:
            o = od / f"{x['id']}.pt"
            if o.exists():
                continue
            t0 = time.perf_counter(); col = x["col"]; key, word = O44.keyword(col, x["name"], Wm); P = PC if col == "context" else PO
            img0 = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); out = {}
            for nm, (ns, fl) in AUGS.items():
                R.NOISE_SEED = ns
                R.one_pass(pipe, rec, np.ascontiguousarray(img0[:, ::-1]) if fl else img0, f"A photograph of a {word}", word)
                Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
                base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
                gL = R37.powered(G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}), Q, 1.0) if base else None
                out[nm] = {"ca": half({m: rec.ca[m] for m in rec.ca_order}), "ga": half(gL),
                           "pair": half({m: rec.pair_qk[m] for m in UP}), "flip": fl, "noise": ns}
                rec.clear()
            R.NOISE_SEED = 0
            tmp = o.with_suffix(".tmp"); torch.save(out, tmp); os.replace(tmp, o)
            print(f"[lab54aug:{a.set}] {x['id']} {time.perf_counter() - t0:.1f}s", flush=True)
            torch.cuda.empty_cache()


def capture_diff(a):
    """Lab addition (run 55, exploratory): DiffEdit-style noise difference |eps(z_t, word prompt) - eps(z_t, "")|,
    channel mean, at 64 x 64, for t in (100, 300, 500) x noise seeds 0-3. -> <W>/<set>/diff/<id>.npz  d [3, 4, 64, 64]"""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_ours44 as O44
    R, DEV = O44.R, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map(); TS, NS = (100, 300, 500), (0, 1, 2, 3)
    X = json.loads((W / a.set / "items.json").read_text())[a.shard::a.num_shards]
    if a.limit:
        X = X[:a.limit]
    od = W / a.set / "diff"; od.mkdir(parents=True, exist_ok=True); enc = {}
    ac = pipe.scheduler.alphas_cumprod.to(DEV)
    with torch.no_grad():
        pn, _ = pipe.encode_prompt(prompt="", device=DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
        for x in X:
            o = od / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword(x["col"], x["name"], Wm); prompt = f"A photograph of a {word}"
            pw, _ = pipe.encode_prompt(prompt=prompt, device=DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            if x["img"] not in enc:
                img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
                z = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(DEV) / 127.5 - 1
                z = F.interpolate(z, size=(R.PX, R.PX), mode="bicubic", align_corners=False).clamp(-1, 1)
                enc = {x["img"]: pipe.vae.encode(z).latent_dist.mean * pipe.vae.config.scaling_factor}
            z0 = enc[x["img"]]; out = np.zeros((len(TS), len(NS), 64, 64), np.float16)
            rec.target = (1,)
            for i, t in enumerate(TS):
                for j, n in enumerate(NS):
                    eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(n)).to(DEV, z0.dtype)
                    zt = ac[t].sqrt() * z0 + (1 - ac[t]).sqrt() * eps; tt = torch.tensor(t, device=DEV)
                    ew = pipe.unet(zt, tt, encoder_hidden_states=pw.float(), return_dict=False)[0]
                    en = pipe.unet(zt, tt, encoder_hidden_states=pn.float(), return_dict=False)[0]
                    out[i, j] = (ew - en).abs().mean(1)[0].cpu().numpy(); rec.clear()
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, d=out); os.replace(tmp, o)
            print(f"[lab54diff:{a.set}] {x['id']} {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "capture", "capture_aug", "capture_diff"])
    ap.add_argument("--set", choices=["dev", "conf", "conf2", "conf3", "conf4"], required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); {"items": items, "capture": capture, "capture_aug": capture_aug, "capture_diff": capture_diff}[a.cmd](a)
