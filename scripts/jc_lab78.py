#!/usr/bin/env python3
"""Run 78 (runs/78_sdxl_goca/PLAN.md; env trdp): GoCA's two fixes (head/layer auto-aggregation, per-pixel rescaling) on
SDXL, ungated and with run 77's gate, on 100 fresh train photos (dev78). Descriptive lab.

items  (CPU) dev78: 50 VOC train + 50 COCO train2017 photos after dev..conf4 and dev76 -> <W>/dev78/items.json, masks/
run    (GPU) [--shard k --num-shards n] [--limit n] -> <W>/maps/<id>.npz (seed|arm|gate, R2|arm|gate at 64 x 64)
score  (CPU) -> <W>/scores/<id>.npz ; report (CPU) -> runs/78_sdxl_goca/result.md

GoCA (arXiv 2603.06178, released code src-main/components/cross_attn_dispatch.py, SDXL config):
  head aggregation   'dot-product w/o clamp': per pixel, head h's weight = <A_h V_h W_h, sum_h' A_h' V_h' W_h'>, normalised
                     to sum 1 over heads (W = to_out[0].weight, no bias)
  layer aggregation  'dot-product similarity': module weight = sum(ref affinity * module's own self-attention map),
                     ref = softmax(q q^T / sqrt(dim)) of up_blocks.1.attentions.0.transformer_blocks.0.attn2's query; self
                     map = head-mean attn1 of the same block, key side bilinear / query side nearest to 64; weights clamped
                     >= 0, normalised; maps bilinear to 64; then clamp >= 0 and normalise over the 77 tokens
  rescaling          'sum-1 rescaling + per-token renorm+': word score / sum of the rescaling tokens' scores, 5 x 5
                     Gaussian blur, per-token min-max
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_lab76 as L76  # noqa: E402

W = Path(os.environ.get("LAB78_WORK", "/home/shafa/sg_comp/jc_lab78"))
W77 = Path("/home/shafa/sg_comp/jc_lab77")
OUT = ROOT / "runs/78_sdxl_goca"
SET = "dev78"; NPH = {"voc": 50, "coco": 50}
T, PX, GRAPH = 100, 1024, "first"
REF = "up_blocks.1.attentions.0.transformer_blocks.0.attn2"
ARMS = ("U60", "U60-Rc", "U60-Rt", "H60", "G70", "G70-Rc", "G70-Rt", "G60-Rc") + (("U60m",) if os.environ.get("LAB78_MODGATE") else ())
GATES = ("none", "gate")


# ---------------------------------------------------------------- items
def items(a):
    import jc_lab54 as L
    import jc_ov42 as O
    ex = L.excluded(); md = W / SET / "masks"; md.mkdir(parents=True, exist_ok=True); X = []; taken = set(); info = {}
    for p in ("dev", "conf", "conf2", "conf3", "conf4"):
        taken |= {x["img"].split(":", 1)[1] for x in json.loads((L.W / p / "items.json").read_text())}
    taken |= {x["img"].split(":", 1)[1] for x in json.loads((L76.W / L76.SET / "items.json").read_text())}
    vt = sorted(l.strip() for l in open(L.VOC_TRAIN) if l.strip()); random.Random(L.SEED).shuffle(vt); n = k = 0
    while n < NPH["voc"]:
        pid = vt[k]; k += 1
        if pid in ex["pascal"] or pid in taken:
            continue
        Lx = L.pascal_items("voc", pid, md)
        if Lx:
            X += Lx; n += 1; taken.add(pid)
    info["voc"] = k
    d = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
    cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
    by = defaultdict(list)
    for an in d["annotations"]:
        by[an["image_id"]].append((cat[an["category_id"]], an))
    pool = sorted(by); random.Random(L.SEED + 2).shuffle(pool); n = k = 0
    while n < NPH["coco"]:
        i = pool[k]; k += 1
        if i in ex["coco"] or str(i) in taken:
            continue
        Lx = L.coco_items(i, imgs[i], by[i], md, O.C40, O.C2V, O.CLS80)
        if Lx:
            X += Lx; n += 1; taken.add(str(i))
    info["coco"] = k
    (W / SET / "items.json").write_text(json.dumps(X, indent=0))
    for col in NPH:
        Lc = [x for x in X if x["col"] == col]
        print(f"{SET} {col}: {len({x['img'] for x in Lc})} photos, {len(Lc)} items ({sum(x['area'] < 0.05 for x in Lc)} small), "
              f"{len({x['name'] for x in Lc})} classes; pool positions scanned {info[col]}", flush=True)


# ---------------------------------------------------------------- recording processor
class St:
    def __init__(self):
        self.clear()

    def clear(self):
        self.pu, self.pg, self.q, self.sa = {}, {}, {}, {}


class Proc:
    def __init__(self, name, st):
        self.name, self.st = name, st

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **kw):
        import torch
        import torch.nn.functional as F
        st, name = self.st, self.name
        if attn.spatial_norm is not None or attn.group_norm is not None or hidden_states.ndim != 3 or attention_mask is not None:
            raise ValueError(f"unexpected attention configuration at {name}")
        b, n, _ = hidden_states.shape; cross = encoder_hidden_states is not None
        ctx = encoder_hidden_states if cross else hidden_states
        if cross and attn.norm_cross:
            ctx = attn.norm_encoder_hidden_states(ctx)
        q, k, v = attn.to_q(hidden_states), attn.to_k(ctx), attn.to_v(ctx)
        hd = attn.heads; d = q.shape[-1] // hd
        sp = lambda x: x.view(b, -1, hd, d).transpose(1, 2)
        q, k, v = sp(q), sp(k), sp(v)
        if not cross:
            st.sa[name] = (q[0].detach().half().clone(), k[0].detach().half().clone())
        else:
            with torch.no_grad():
                P = (q[0].float() @ k[0].float().transpose(-1, -2) * attn.scale).softmax(-1)          # [h, n, 77]
                st.pu[name] = P.mean(0)
                o = P @ v[0].float()                                                                    # A_h V_h [h, n, d]
                Wo = attn.to_out[0].weight.float().view(-1, hd, d)                                     # [C, h, d]
                c = torch.einsum("hnd,chd->hnc", o, Wo)                                                # A_h V_h W_h
                wt = (c * c.sum(0, keepdim=True)).sum(-1); del c                                       # [h, n]
                wt = torch.nan_to_num(wt / wt.sum(0, keepdim=True))
                st.pg[name] = (P * wt[..., None]).sum(0)
                st.q[name] = q[0].detach().float()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, -1, hd * d).to(q.dtype)
        out = attn.to_out[1](attn.to_out[0](out))
        return out / attn.rescale_output_factor


def up64(m, side):
    import torch.nn.functional as F
    return F.interpolate(m.float().T.reshape(1, -1, side, side), size=(64, 64), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)


def layer_weight(ref, qk):
    """GoCA 'dot-product similarity': sum(ref affinity * head-mean self-attention resized to the ref grid)."""
    import torch
    import torch.nn.functional as F
    q, k = qk[0].float(), qk[1].float()
    S = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1).mean(0); s = math.isqrt(S.shape[0])
    if s != 64:
        S = S.reshape(s, s, s, s)
        S = F.interpolate(S, (64, 64), mode="bilinear").permute(2, 3, 0, 1)
        S = F.interpolate(S, (64, 64), mode="nearest").permute(2, 3, 0, 1)
    return float((ref.reshape(-1) * S.reshape(-1)).sum())


def blur5(x):
    import torchvision.transforms.functional as TF
    return TF.gaussian_blur(x[None, None], kernel_size=5)[0, 0]


def run(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_realvoc as R
    import jc_ours44 as O44, jc_d166 as D66
    from src.segmentation.attention_aggregation import find_token_subsequence
    R37, M = O44.R37, O44.M
    pipe, rec, graphs = L76.load("sdxl"); Wm = R.word_map(); tok = pipe.tokenizer
    st = St(); pipe.unet.set_attn_processor({n: Proc(n.removesuffix(".processor"), st) for n in pipe.unet.attn_processors})
    P = M.to_dev({k: dict(v) for k, v in torch.load(W77 / "ov42" / "fit.pt", weights_only=False)["fit"]["20"].items()})
    gset = json.loads((W77 / "sets.json").read_text())[json.loads((W77 / "choice.json").read_text())["arm"]]
    X = json.loads((W / SET / "items.json").read_text())[a.shard::a.num_shards]; X = X[:a.limit] if a.limit else X
    od = W / "maps"; od.mkdir(parents=True, exist_ok=True); first = True
    for x in X:
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword(x["col"], x["name"], Wm); prompt = f"A photograph of a {word}"
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        rec.clear(); st.clear()
        # one noised pass, as jc_lab76.one_pass (fixed noise, no guidance); this file's processors record into st
        with torch.no_grad():
            xx = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(R.DEV) / 127.5 - 1
            xx = F.interpolate(xx, size=(PX, PX), mode="bicubic", align_corners=False).clamp(-1, 1)
            z0 = pipe.vae.encode(xx.to(pipe.vae.dtype)).latent_dist.mean * pipe.vae.config.scaling_factor
            eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(R.NOISE_SEED)).to(R.DEV, z0.dtype)
            ac = pipe.scheduler.alphas_cumprod.to(R.DEV); zt = ac[T].sqrt() * z0 + (1 - ac[T]).sqrt() * eps
            import jc_d175 as D
            pe, pooled = D._xl_embed(pipe, prompt); tid = torch.tensor([[PX, PX, 0, 0, PX, PX]], device=R.DEV, dtype=pe.dtype)
            pipe.unet(zt.to(pe.dtype), torch.tensor(T, device=R.DEV), encoder_hidden_states=pe,
                      added_cond_kwargs={"text_embeds": pooled, "time_ids": tid}, return_dict=False)
            ids = tok(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
            tgt = list(find_token_subsequence(ids, tok(word, add_special_tokens=False)["input_ids"]))
            pho = list(find_token_subsequence(ids, tok("photograph", add_special_tokens=False)["input_ids"]))
            eos = ids.index(tok.eos_token_id); Rc = pho + tgt; Rt = list(range(1, eos))
            ca = sorted(st.pu); side = {m: math.isqrt(st.pu[m].shape[0]) for m in ca}
            low = [m for m in ca if m.startswith(L76.XL_LOW)]
            assert len(ca) == 70 and len(low) == 60 and REF in st.q and len(st.sa) == 70
            # layer weights (GoCA)
            rq = st.q[REF].permute(1, 0, 2).reshape(st.q[REF].shape[1], -1)
            ref = torch.softmax(rq @ rq.T / math.sqrt(rq.shape[-1]), -1)
            lw = {m: max(layer_weight(ref, st.sa[m[:-5] + "attn1"]), 0.0) for m in ca}; del ref
            agg = {}
            def mean_up(src, ms, w=None):
                ww = {m: (1.0 if w is None else w[m]) for m in ms}; tot = sum(ww.values())
                A = sum(up64(src[m], side[m]) * (ww[m] / tot) for m in ms)                          # [64, 64, 77]
                return A
            agg["U60"] = mean_up(st.pu, low); agg["H60"] = mean_up(st.pg, low)
            G70 = mean_up(st.pg, ca, lw).clamp(min=0); G70 = G70 / G70.sum(-1, keepdim=True)
            G60 = mean_up(st.pg, low, lw).clamp(min=0); G60 = G60 / G60.sum(-1, keepdim=True)
            def raw(A):
                return A[..., tgt].mean(-1)
            def resc(A, fac):
                s = A[..., tgt].mean(-1) / A[..., fac].sum(-1).clamp_min(1e-12); return blur5(s)
            seeds = {"U60": raw(agg["U60"]), "U60-Rc": resc(agg["U60"], Rc), "U60-Rt": resc(agg["U60"], Rt), "H60": raw(agg["H60"]),
                     "G70": raw(G70), "G70-Rc": resc(G70, Rc), "G70-Rt": resc(G70, Rt), "G60-Rc": resc(G60, Rc)}
            # gate (run 77's chosen set; consensus at 64, applied to the seed)
            Q = {m: F.normalize(st.q[m].permute(1, 0, 2).reshape(st.q[m].shape[1], -1), dim=-1) for m in gset}
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            cb = (sum(F.interpolate(base[m].float().view(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                      for m in base) / len(base)).clamp(0, 1) if base else None
            mm = lambda s: (s - s.min()) / (s.max() - s.min()).clamp_min(1e-12)
            if "U60m" in ARMS:       # run 77's module-level gating: each block's word map times the gate area-resized to its side
                gm = {m: (F.interpolate(cb[None, None], size=(side[m], side[m]), mode="area")[0, 0] if cb is not None else 1) for m in low}
                um = lambda g: sum(F.interpolate((st.pu[m][:, tgt].mean(-1).reshape(side[m], side[m]) * (g[m] if g else 1))[None, None],
                                                 size=(64, 64), mode="bilinear", align_corners=False)[0, 0] for m in low) / len(low)
                seeds["U60m"] = um(None); seedg_m = um(gm)
            names = []; S = []
            for arm in ARMS:
                for gt in GATES:
                    s = mm(seeds[arm]); s = mm(s * cb) if (gt == "gate" and cb is not None) else s
                    if arm == "U60m" and gt == "gate":
                        s = mm(seedg_m)
                    names.append(f"{arm}|{gt}"); S.append(s.reshape(-1))
            S = torch.stack(S); Gr = D66.graph([st.sa[m] for m in graphs[GRAPH]]); _, R2 = D66.d1_r2(Gr, S); del Gr
        if first:
            top = sorted(lw.items(), key=lambda kv: -kv[1])[:5]
            print(f"[lab78] {len(ca)} blocks ({len(low)} low); gate {len(base)} of {len(gset)}; content tokens {Rc}, text tokens {Rt}; "
                  f"top layer weights " + ", ".join(f"{m.replace('.attentions.', '.a').replace('.transformer_blocks.', '.b')[:-6]} {v / sum(lw.values()):.3f}" for m, v in top), flush=True)
            first = False
        d = {}
        for i, nm in enumerate(names):
            d[f"seed|{nm}"] = S[i].reshape(64, 64).cpu().numpy().astype(np.float16); d[f"R2|{nm}"] = R2[i].reshape(64, 64).cpu().numpy().astype(np.float16)
        assert all(np.isfinite(v.astype(np.float32)).all() for v in d.values())
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[lab78] {x['id']} {x['name']} {time.perf_counter() - t0:.1f}s", flush=True)
        st.clear(); torch.cuda.empty_cache()


def score(a):
    import multiprocessing as mp
    import torch
    torch.set_num_threads(1); od = W / "scores"; od.mkdir(parents=True, exist_ok=True)
    fs = sorted(f for f in (W / "maps").glob("*.npz") if ".tmp" not in f.name)
    with mp.Pool(a.workers) as p:
        list(p.imap_unordered(L76._score_one, [(f, str(W / SET / "masks"), str(od)) for f in fs]))
    print(f"scored {len(fs)} dev78 items", flush=True)


def report(a):
    from jc_ladder70 import Set
    X = {x["id"]: x for x in json.loads((W / SET / "items.json").read_text())}
    fs = sorted(f for f in (W / "scores").glob("*.npz") if ".tmp" not in f.name); it = [X[f.stem] for f in fs]
    Z = [np.load(f) for f in fs]; keys = [str(k) for k in Z[0]["keys"]]; C = np.stack([z["c"] for z in Z]); ki = {k: i for i, k in enumerate(keys)}
    cols = {"VOC": [i for i, x in enumerate(it) if x["col"] == "voc"], "COCO": [i for i, x in enumerate(it) if x["col"] == "coco"]}
    sets = {c: Set(np.array([it[i]["cls"] for i in ix]), np.array([it[i]["img"] for i in ix]), a.boot) for c, ix in cols.items()}
    get = lambda k, c: C[cols[c], ki[k]]
    nv, nc = len(cols["VOC"]), len(cols["COCO"])
    L = ["# Run 78: GoCA's fixes on SDXL, dev78 (`PLAN.md`)\n",
         f"{len({x['img'] for x in it})} photos, {len(it)} items ({nv} VOC, {nc} COCO). Class-macro mIoU at 0.55 on the 64 x 64 map, no filter. "
         "R2 = walk + two re-seeding rounds. Δ vs U60 with the same gate state, paired photo bootstrap.\n",
         "| Seed | Gate | seed VOC | seed COCO | R2 VOC | R2 COCO | mean | Δ R2 VOC [95%] | Δ R2 COCO [95%] |", "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for arm in ARMS:
        for gt in GATES:
            nm = f"{arm}|{gt}"; r = {c: sets[c].miou(get(f"R2|{nm}", c)) for c in cols}; s = {c: sets[c].miou(get(f"seed|{nm}", c)) for c in cols}
            dl = {c: sets[c].delta(get(f"R2|{nm}", c), get(f"R2|U60|{gt}", c)) for c in cols} if arm != "U60" else None
            fd = lambda v: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*v)
            L.append(f"| {arm} | {gt} | {s['VOC']:.3f} | {s['COCO']:.3f} | {r['VOC']:.3f} | {r['COCO']:.3f} | {(r['VOC'] + r['COCO']) / 2:.3f} | "
                     + (f"{fd(dl['VOC'])} | {fd(dl['COCO'])} |" if dl else "— | — |"))
    L += ["\nArms: U60 = run 77's seed (60 low-level blocks, head mean, raw word probability); -Rc / -Rt = GoCA per-pixel rescaling over "
          "content-word tokens ('photograph' + the word) / all text tokens (no start, end or padding tokens), with GoCA's 5 x 5 blur; "
          "H60 = GoCA head weights only; G70 = GoCA head + layer aggregation over all 70 blocks (G70-Rc = GoCA's SDXL configuration); "
          "G60-Rc = the same over the 60 low-level blocks. Gate = run 77's chosen consensus gate (T5) on the seed."]
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("items")
    p = sp.add_parser("run"); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("score"); p.add_argument("--workers", type=int, default=16)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"items": items, "run": run, "score": score, "report": report}[a.cmd](a)
