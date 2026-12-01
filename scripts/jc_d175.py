#!/usr/bin/env python3
"""Run 75 (paper 2 backbone table, descriptive): NEGATE on SD 2.1-base and SDXL, real VOC val and COCO val2017 (env trdp).

Only the backbone changes. Every setting is paper 2's method as on SD 1.5, untuned: one noised pass at t = 100 (fixed
noise, seed 0), prompt "A photograph of a {word}", uniform cross-attention seed, per-module negative-contrast gates
(object profile + 4 false-activation centroids, gamma 1) averaged over the modules below the highest attention
resolution (low-resolution consensus), walk on the last decoder block's self-attention (tau 0.6, alpha 0.9, 60 steps)
with two re-seeding rounds, guided filter, threshold 0.55. Seeds: u- (no gate) and ours, from the same pass.

Backbones
  sd21  SD 2.1-base, 512 px. Same block layout as SD 1.5: the same 11 cross-attention modules, consensus below 64 x 64,
        walk on up_blocks.3.attentions.{0,1,2} attn1. Profiles: run 47's SD 2.1 rebuild (same 1,600 size-20 photos,
        same recipe; <CACHE>/jc_sd21_47/ov42/fit.pt). Loaded through jc_sd21_47.setup().
  sdxl  SDXL base 1.0, 1024 px (fp16 U-Net, fp32 VAE). Each spatial transformer has 2 or 10 blocks; the module of a
        transformer is its FIRST block (transformer_blocks.0), giving 11 cross-attention modules: down_blocks.1 (2,
        64 x 64), down_blocks.2 (2, 32 x 32), mid (1, 32 x 32), up_blocks.0 (3, 32 x 32), up_blocks.1 (3, 64 x 64).
        Consensus = the six 32 x 32 modules (below the highest resolution). Walk graph = up_blocks.1.attentions.{0,1,2}
        .transformer_blocks.0.attn1 (64 x 64, 4,096 nodes). Text keys: the concatenated SDXL prompt embedding of the word
        alone; time_ids (1024, 1024, 0, 0, 1024, 1024). Profiles rebuilt here with run 42's dump and size-20 fit code.

prof-xl   (CPU) <W>/sdxl/ov42/items_prof.json = run 42's 1,600 size-20 profile photos (as run 47)
dump-xl   (GPU) jc_ov42.dump on SDXL                    -> <W>/sdxl/ov42/dump/
fit-xl    (CPU) size-20 profiles (run 47's fit42 code)  -> <W>/sdxl/ov42/fit.pt
capture   (GPU) --bb sd21|sdxl --set voc|coco          -> <W>/<bb>/cap_real_<set>/
score     run 66's scorer: D166_WORK=<W>/<bb> D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom real ...
report    (CPU) SD 1.5 from run 73 (u-, ours) and the two new backbones -> runs/75_backbones/result<tag>.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("D175_ROOT", "/home/shafa/sg_comp/jc_d175"))
OUT = ROOT / "runs/75_backbones"
SEEDS = ("u-", "ours")
PROPS = ("seed", "R2")
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}
XL_ID = os.environ.get("SDXL_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
XL_PX, T_NOISE = 1024, 100
XL_CA = ([f"down_blocks.1.attentions.{i}.transformer_blocks.0.attn2" for i in (0, 1)]
         + [f"down_blocks.2.attentions.{i}.transformer_blocks.0.attn2" for i in (0, 1)]
         + ["mid_block.attentions.0.transformer_blocks.0.attn2"]
         + [f"up_blocks.0.attentions.{i}.transformer_blocks.0.attn2" for i in (0, 1, 2)]
         + [f"up_blocks.1.attentions.{i}.transformer_blocks.0.attn2" for i in (0, 1, 2)])
XL_UP = [f"up_blocks.1.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]


# ---------------------------------------------------------------- SDXL adapter (patches jc_realvoc / jc_trio in place)
def _xl_load():
    import torch
    import jc_realvoc as R
    from diffusers import StableDiffusionXLPipeline
    pipe = StableDiffusionXLPipeline.from_pretrained(XL_ID, torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to(R.DEV)
    pipe.vae.to(torch.float32); pipe.set_progress_bar_config(disable=True)
    rec = R.Rec(); rec.ca_order = list(XL_CA); rec.ca_names = set(XL_CA); rec.pair = {m[:-5] + "attn1" for m in XL_CA}; rec.grid = set()
    names = {n.removesuffix(".processor") for n in pipe.unet.attn_processors}
    missing = (rec.ca_names | rec.pair | set(XL_UP)) - names
    if missing:
        raise ValueError(f"SDXL modules missing {sorted(missing)}")
    pipe.unet.set_attn_processor({n: R.Proc(n.removesuffix(".processor"), rec) for n in pipe.unet.attn_processors})
    return pipe, rec


def _xl_embed(pipe, prompt):
    pe, _, pooled, _ = pipe.encode_prompt(prompt=prompt, device=pipe.device, num_images_per_prompt=1, do_classifier_free_guidance=False)
    return pe, pooled


def _xl_one_pass(pipe, rec, img_u8, prompt, word):
    import torch
    import torch.nn.functional as F
    import jc_realvoc as R
    from src.segmentation.attention_aggregation import find_token_subsequence
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1)[None].float().to(R.DEV) / 127.5 - 1
        x = F.interpolate(x, size=(XL_PX, XL_PX), mode="bicubic", align_corners=False).clamp(-1, 1)
        z0 = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
        eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(R.NOISE_SEED)).to(R.DEV, z0.dtype)
        ac = pipe.scheduler.alphas_cumprod.to(R.DEV)
        zt = ac[T_NOISE].sqrt() * z0 + (1 - ac[T_NOISE]).sqrt() * eps
        pe, pooled = _xl_embed(pipe, prompt)
        ids = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
        rec.target = find_token_subsequence(ids, pipe.tokenizer(word, add_special_tokens=False)["input_ids"])
        rec.clear()
        tid = torch.tensor([[XL_PX, XL_PX, 0, 0, XL_PX, XL_PX]], device=R.DEV, dtype=pe.dtype)
        pipe.unet(zt.to(pe.dtype), torch.tensor(T_NOISE, device=R.DEV), encoder_hidden_states=pe,
                  added_cond_kwargs={"text_embeds": pooled, "time_ids": tid}, return_dict=False)
    if set(rec.ca) != rec.ca_names or set(rec.pair_qk) != rec.pair:
        raise ValueError("missing recorded attention (SDXL)")


def _xl_class_keys(rt, classes):
    """As jc_trio.class_keys, with SDXL's concatenated text embedding of the word alone."""
    import torch
    from src.segmentation.attention_aggregation import find_token_subsequence
    pipe = rt["pipe"]; tok = pipe.tokenizer; K = {}
    with torch.no_grad():
        for c in classes:
            emb, _ = _xl_embed(pipe, c)
            ids = tok(c, padding="max_length", max_length=77, truncation=True)["input_ids"]
            tgt = list(find_token_subsequence(ids, tok(c, add_special_tokens=False)["input_ids"]))
            kd = {}
            for m in rt["ca_modules"]:
                mod = pipe.unet.get_submodule(m); k = mod.to_k(emb); d = k.shape[-1] // mod.heads
                kd[m] = k.view(1, -1, mod.heads, d).transpose(1, 2)[0].float()
            K[c] = (kd, tgt)
    return K


def setup(bb):
    """-> (R, O, fit path, graph modules); R = jc_realvoc (patched for SDXL), O = jc_ov42."""
    if bb == "sd21":
        import jc_sd21_47 as S
        R, O, _ = S.setup(); import jc_d166 as D66
        return R, O, S.W / "ov42" / "fit.pt", list(D66.UP)
    import jc_realvoc as R
    import jc_ov42 as O
    import jc_trio as T
    R.load = _xl_load; R.one_pass = _xl_one_pass; T.class_keys = _xl_class_keys; O.WORK = W / "sdxl" / "ov42"
    return R, O, O.WORK / "fit.pt", list(XL_UP)


# ---------------------------------------------------------------- SDXL profiles
def prof_xl(a):
    import jc_ov42 as O0
    src = json.loads((O0.WORK / "items_prof.json").read_text())
    keep = [x for x in src["items"] if x["rank"] < 20]
    assert len(keep) == 1600 and sum(len(x["negw"]) for x in src["items"] if x["rank"] >= 20) == 0
    d = W / "sdxl" / "ov42"; d.mkdir(parents=True, exist_ok=True)
    (d / "items_prof.json").write_text(json.dumps(dict(src, items=keep))); print(f"SDXL profile photos: {len(keep)}", flush=True)


def dump_xl(a):
    R, O, _, _ = setup("sdxl")
    O.dump(argparse.Namespace(shard=a.shard, num_shards=a.num_shards, max_items=a.limit, tag=""))


def fit_xl(a):
    import torch
    import torch.nn.functional as F
    R, O, fitp, _ = setup("sdxl"); M = O.M; torch.set_num_threads(a.workers)
    Pj = json.loads((O.WORK / "items_prof.json").read_text())
    fs = sorted(f for f in (O.WORK / "dump").glob("p*.npz") if not f.stem.endswith(".tmp"))
    assert a.smoke or len(fs) == len(Pj["items"]), (len(fs), len(Pj["items"]))
    mods = [str(x) for x in np.load(fs[0])["modules"]]; nM = len(mods)
    obj = defaultdict(list); neg = defaultdict(list)
    for f in fs:
        z = np.load(f); c = str(z["cls"]); r_ = int(z["rank"])
        for mi in range(nM):
            obj[(c, mi)].append((r_, torch.from_numpy(z[f"o_{mi:02d}"]), int(z[f"ko_{mi:02d}"])))
        for k in z.files:
            if k.startswith("n_"):
                _, mi, wk = k.split("_"); neg[(O.CLS80[int(wk)], int(mi))].append(torch.from_numpy(z[k].astype(np.float32)))
    FIT = {"mo": {}, "neg": {}}; nneg = {}
    for (c, mi), L in obj.items():
        L.sort(key=lambda x: x[0]); sub = L[:20]; FIT["mo"][(c, mods[mi])] = sum(x[1] for x in sub) / sum(x[2] for x in sub)
    for (c, mi), parts in neg.items():
        X = F.normalize(torch.cat(parts), dim=1); C4, _, _ = M.cluster(X, 4); FIT["neg"][(c, mods[mi])] = {4: C4}; nneg[(c, mi)] = int(X.shape[0])
    torch.save({"fit": {"20": FIT}, "modules": mods, "npos": Pj["npos"], "nneg_photos": Pj["nneg"], "model": XL_ID}, fitp)
    print(f"fit (SDXL): {len(fs)} photos; {len(obj)} object pairs; {len(neg)} negative pairs; negative queries min "
          f"{min(nneg.values()) if nneg else 0}", flush=True)


# ---------------------------------------------------------------- capture
def capture(a):
    import torch
    from PIL import Image
    R, O, fitp, UP = setup(a.bb)
    import jc_ours44 as O44, jc_d166 as D66
    from jc_real44 import WORK as W44
    R37, G36, M, DEV = O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    F20 = torch.load(fitp, weights_only=False)["fit"]["20"]
    P = M.to_dev({"mo": dict(F20["mo"]), "neg": dict(F20["neg"])})
    it = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]][a.shard::a.num_shards]
    it = it[:a.limit] if a.limit else it
    out = W / a.bb / f"cap_real_{a.set}"; out.mkdir(parents=True, exist_ok=True)
    w_u = torch.full((len(rec.ca_order),), 1 / len(rec.ca_order), device=DEV); first = True
    with torch.no_grad():
        for x in it:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword(a.set, x["cls"], Wm)
            path = O44.COCO / x["path"] if a.set == "coco" else ROOT / x["path"]
            R.one_pass(pipe, rec, np.asarray(Image.open(path).convert("RGB")), f"A photograph of a {word}", word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; top = max(res.values())
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            cons = G36.consensus(base, {m: (1.0 if res[m] < top else 0.0) for m in base}) if base else {}
            G = {"u-": None, "ours": cons}
            S = torch.stack([R.make_seed(rec, w_u, None if G[s] is None else R37.powered(G[s], Q, 1.0)).float().reshape(-1) for s in SEEDS])
            S = D66.mmb(S); Gr = D66.graph([rec.pair_qk[m] for m in UP]); _, R2 = D66.d1_r2(Gr, S); del Gr
            maps = {"seed": S, "R2": R2}
            if first:
                print(f"[d175:{a.bb}] modules {len(rec.ca_order)} res {sorted(set(res.values()))}; consensus over "
                      f"{sum(1 for m in base if res[m] < top)} of {len(base)} gated modules; graph {UP}", flush=True)
                first = False
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(SEEDS)) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in SEEDS for p in PROPS]), cls=x["cls"],
                     miss=len(Q) - len(base), area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[d175:{a.bb}:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    src = [("SD 1.5", "512", Path("/home/shafa/sg_comp/jc_d173")), ("SD 2.1-base", "512", W / "sd21"), ("SDXL", "1024", W / "sdxl")]
    cols = [("VOC val", "voc", None), ("COCO, 20 VOC classes", "coco", True), ("COCO, 60 other classes", "coco", False)]
    L = ["# Run 75: paper 2 backbone table (`PLAN.md`)\n",
         "Class-macro mIoU at 0.55, method read-out (walk + two re-seeding rounds + edge-aware filter). SD 1.5 rows: run 73 "
         "(same items and read-out). 'none' and NEGATE come from the same pass per backbone; paired photo bootstrap "
         f"({a.boot}) for the differences.\n",
         "## 1. mIoU\n", "| Backbone | Resolution | Gate | " + " | ".join(c[0] for c in cols) + " | items |", "|---|---|---|" + "---:|" * len(cols) + "---|"]
    D = ["\n## 2. NEGATE − none [95%]\n", "| Backbone | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for nm, px, d in src:
        cells = {}
        for cn, s, sub in cols:
            Z = [np.load(f) for f in sorted((d / f"scores_real_{s}").glob("*.npz")) if ".tmp" not in f.name] if (d / f"scores_real_{s}").exists() else []
            if sub is not None:
                Z = [z for z in Z if (str(z["cls"]) in VOC20) == sub]
            if not Z:
                cells[cn] = None; continue
            S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
            g = lambda k: np.stack([at(z[k]) for z in Z])
            cells[cn] = (S.miou(g("u-|R2|g")), S.miou(g("ours|R2|g")), S.delta(g("ours|R2|g"), g("u-|R2|g")), len(Z))
        f = lambda v: "--" if v is None else f"{v:.3f}"
        L.append(f"| {nm} | {px} | none | " + " | ".join(f(c[0] if c else None) for c in cells.values()) + " | " + " / ".join(str(c[3]) if c else "0" for c in cells.values()) + " |")
        L.append(f"| | | NEGATE | " + " | ".join(f(c[1] if c else None) for c in cells.values()) + " | |")
        D.append(f"| {nm} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*c[2]) if c else "--" for c in cells.values()) + " |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L + D) + "\n"); print("\n".join(L + D))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prof-xl")
    p = sp.add_parser("dump-xl"); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("fit-xl"); p.add_argument("--workers", type=int, default=16); p.add_argument("--smoke", action="store_true")
    p = sp.add_parser("capture"); p.add_argument("--bb", required=True, choices=["sd21", "sdxl"]); p.add_argument("--set", required=True, choices=["voc", "coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"prof-xl": prof_xl, "dump-xl": dump_xl, "fit-xl": fit_xl, "capture": capture, "report": report}[a.cmd](a)
