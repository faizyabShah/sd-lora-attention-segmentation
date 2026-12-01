#!/usr/bin/env python3
"""Run 76 stage A (runs/76_backbone_settings/PLAN.md; env trdp): per-backbone read-out settings on fresh train photos.

items    (CPU) dev76: 40 VOC train + 40 COCO train2017 photos, continuing run 54's pool after dev..conf4
                -> <W>/dev76/items.json, masks/<id>.npz (truth, ignore, other)
capture  (GPU) --bb sd15|sd21|sdxl [--shard k --num-shards n] [--limit n]  -> <W>/<bb>/maps/<id>.npz
                one pass per (t, input size); per pass: every cross-attention module's target map (ca|cfg|module),
                the seed of every candidate (seed|cfg|fam) and its re-seeded walk R2 (R2|cfg|fam|graph), all fp16
score    (CPU) --bb ... -> <W>/<bb>/scores/<id>.npz  (tp, fp, fn per map at 0.55; mask-size bilinear, min-max)
select   (CPU) -> runs/76_backbone_settings/stageA.md (selection rule A, descriptive tables)
repro    (GPU) --bb sd21|sdxl : run 75's configuration on one VOC val item vs run 75's stored u- seed and R2
"""
from __future__ import annotations

import argparse, itertools, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("LAB76_WORK", "/home/shafa/sg_comp/jc_lab76"))
OUT = ROOT / "runs/76_backbone_settings"
SET = "dev76"
NPH = {"voc": 40, "coco": 40}
TS = (50, 100, 200, 400)
PXS = {"sd15": (512,), "sd21": (512,), "sdxl": (512, 768, 1024)}
THR = 0.55
SD_RES = (8, 16, 32, 64)
SD_FAMS = [tuple(c) for k in range(1, 5) for c in itertools.combinations(SD_RES, k)]        # 15 resolution subsets
XL_FAMS = [(lv, bl) for lv in (("low",), ("high",), ("low", "high")) for bl in ("first", "all")]
XL_LOW = ("down_blocks.2.", "mid_block.", "up_blocks.0.")
_RLOAD = None                                  # jc_realvoc.load before patch_profiles replaces it
RUN75 = {"sd15": ("t100_px512", "r8-16-64", "up3"), "sd21": ("t100_px512", "r8-16-64", "up3"),
         "sdxl": ("t100_px1024", "low-high|first", "first")}


def cfgname(t, px):
    return f"t{t}_px{px}"


def famname(bb, f):
    return "r" + "-".join(map(str, f)) if bb != "sdxl" else "-".join(f[0]) + "|" + f[1]


# ---------------------------------------------------------------- items
def items(a):
    import jc_lab54 as L
    import jc_ov42 as O
    ex = L.excluded(); md = W / SET / "masks"; md.mkdir(parents=True, exist_ok=True); X = []; info = {}; taken = set()
    for p in ("dev", "conf", "conf2", "conf3", "conf4"):
        taken |= {x["img"].split(":", 1)[1] for x in json.loads((L.W / p / "items.json").read_text())}
    vt = sorted(l.strip() for l in open(L.VOC_TRAIN) if l.strip()); random.Random(L.SEED).shuffle(vt)
    n = k = 0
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


# ---------------------------------------------------------------- backbones
def load(bb):
    """-> pipe, rec (records every cross-attention module and every candidate graph layer), graph sets."""
    import jc_realvoc as R
    if bb == "sdxl":
        import jc_d175 as D
        pipe, rec = D._xl_load()
        graphs = {"first": [f"up_blocks.1.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)],
                  "all": [f"up_blocks.1.attentions.{i}.transformer_blocks.{j}.attn1" for i in range(3) for j in range(2)]}
    else:
        if bb == "sd21":
            import jc_sd21_47 as S
            S.setup()
        else:
            import jc_realvoc as R0
            assert "v1-5" in R0.MODEL
        pipe, rec = (_RLOAD or R.load)()
        graphs = {"up3": [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]}
    names = {n.removesuffix(".processor") for n in pipe.unet.attn_processors}
    rec.ca_order = sorted(n for n in names if n.endswith("attn2")); rec.ca_names = set(rec.ca_order)
    rec.pair = set().union(*graphs.values()); rec.grid = set()
    assert rec.pair <= names
    return pipe, rec, graphs


def one_pass(bb, pipe, rec, img_u8, prompt, word, t, px):
    import torch
    import torch.nn.functional as F
    import jc_realvoc as R
    from src.segmentation.attention_aggregation import find_token_subsequence
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1)[None].float().to(R.DEV) / 127.5 - 1
        x = F.interpolate(x, size=(px, px), mode="bicubic", align_corners=False).clamp(-1, 1)
        z0 = pipe.vae.encode(x.to(pipe.vae.dtype)).latent_dist.mean * pipe.vae.config.scaling_factor
        eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(R.NOISE_SEED)).to(R.DEV, z0.dtype)
        ac = pipe.scheduler.alphas_cumprod.to(R.DEV)
        zt = ac[t].sqrt() * z0 + (1 - ac[t]).sqrt() * eps
        ids = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
        rec.target = find_token_subsequence(ids, pipe.tokenizer(word, add_special_tokens=False)["input_ids"])
        rec.clear()
        if bb == "sdxl":
            import jc_d175 as D
            pe, pooled = D._xl_embed(pipe, prompt)
            tid = torch.tensor([[px, px, 0, 0, px, px]], device=R.DEV, dtype=pe.dtype)
            pipe.unet(zt.to(pe.dtype), torch.tensor(t, device=R.DEV), encoder_hidden_states=pe,
                      added_cond_kwargs={"text_embeds": pooled, "time_ids": tid}, return_dict=False)
        else:
            pe, _ = pipe.encode_prompt(prompt=prompt, device=R.DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            pipe.unet(zt, torch.tensor(t, device=R.DEV), encoder_hidden_states=pe.float(), return_dict=False)
    if set(rec.ca) != rec.ca_names or set(rec.pair_qk) != rec.pair:
        raise ValueError("missing recorded attention")


def families(bb, mods):
    """{family name: [modules]} for this backbone (mods: {module: side})."""
    if bb != "sdxl":
        top = max(mods.values()); scale = 64 // top                     # sides as at 512 px
        return {famname(bb, f): [m for m, s in mods.items() if s * scale in f] for f in SD_FAMS}
    out = {}
    for f in XL_FAMS:
        lv, bl = f
        out[famname(bb, f)] = [m for m in mods if ("low" if m.startswith(XL_LOW) else "high") in lv
                               and (bl == "all" or ".transformer_blocks.0." in m)]
    return out


def seed_of(rec, ms, g):
    import torch
    import torch.nn.functional as F
    s = 0
    for m in ms:
        t = rec.ca[m].float(); side = math.isqrt(t.numel())
        s = s + F.interpolate(t.reshape(1, 1, side, side), size=(g, g), mode="bilinear", align_corners=False)[0, 0]
    s = (s / len(ms)).reshape(-1)
    return (s - s.min()) / (s.max() - s.min()).clamp_min(1e-12)


def to64(v, g):
    import torch.nn.functional as F
    if g == 64:
        return v.reshape(64, 64)
    return F.interpolate(v.float().reshape(1, 1, g, g), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]


def capture(a):
    import torch
    from PIL import Image
    import jc_realvoc as R
    import jc_ours44 as O44, jc_d166 as D66
    pipe, rec, graphs = load(a.bb); Wm = R.word_map()
    X = json.loads((W / SET / "items.json").read_text())[a.shard::a.num_shards]
    X = X[:a.limit] if a.limit else X
    od = W / a.bb / "maps"; od.mkdir(parents=True, exist_ok=True); first = True
    for x in X:
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); _, word = O44.keyword(x["col"], x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); out = {}
        for px in PXS[a.bb]:
            for t in TS:
                cf = cfgname(t, px)
                one_pass(a.bb, pipe, rec, img, f"A photograph of a {word}", word, t, px)
                mods = {m: math.isqrt(rec.ca[m].numel()) for m in rec.ca_order}
                fams = families(a.bb, mods); g = math.isqrt(rec.pair_qk[graphs[next(iter(graphs))][0]][0].shape[1])
                with torch.no_grad():
                    S = torch.stack([seed_of(rec, ms, g) for ms in fams.values()])
                    for gn, gl in graphs.items():
                        Gr = D66.graph([rec.pair_qk[m] for m in gl]); _, R2 = D66.d1_r2(Gr, S); del Gr
                        for i, fn in enumerate(fams):
                            out[f"R2|{cf}|{fn}|{gn}"] = to64(R2[i], g).cpu().numpy().astype(np.float16)
                    for i, fn in enumerate(fams):
                        out[f"seed|{cf}|{fn}"] = to64(S[i], g).cpu().numpy().astype(np.float16)
                for m in rec.ca_order:
                    s = mods[m]; out[f"ca|{cf}|{m}"] = rec.ca[m].float().reshape(s, s).cpu().numpy().astype(np.float16)
                if first:
                    lv = defaultdict(list)
                    for m, s in mods.items():
                        lv[s].append(m)
                    print(f"[lab76:{a.bb}] {cf}: modules {len(mods)} by side " + ", ".join(f"{s}: {len(v)}" for s, v in sorted(lv.items()))
                          + f"; graph grid {g}; families " + "; ".join(f"{k} ({len(v)})" for k, v in fams.items()), flush=True)
                rec.clear(); torch.cuda.empty_cache()
            first = False
        assert all(np.isfinite(v.astype(np.float32)).all() for v in out.values())
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **out); os.replace(tmp, o)
        print(f"[lab76:{a.bb}] {x['id']} {x['name']} {len(out)} maps {time.perf_counter() - t0:.1f}s", flush=True)


def repro(a):
    """run 75's configuration on one VOC val item: our seed / R2 vs run 75's stored u-|seed, u-|R2."""
    import torch
    from PIL import Image
    import jc_realvoc as R
    import jc_ours44 as O44, jc_d166 as D66
    from jc_real44 import WORK as W44
    pipe, rec, graphs = load(a.bb); Wm = R.word_map()
    x = [x for x in json.loads((W44 / "items.json").read_text())["voc"] if x["primary"]][0]
    key, word = O44.keyword("voc", x["cls"], Wm)
    cf, fn, gn = RUN75[a.bb]; t = int(cf.split("_")[0][1:]); px = int(cf.split("px")[1])
    one_pass(a.bb, pipe, rec, np.asarray(Image.open(ROOT / x["path"]).convert("RGB")), f"A photograph of a {word}", word, t, px)
    mods = {m: math.isqrt(rec.ca[m].numel()) for m in rec.ca_order}; ms = families(a.bb, mods)[fn]
    S = seed_of(rec, ms, 64)[None]; Gr = D66.graph([rec.pair_qk[m] for m in graphs[gn]]); _, R2 = D66.d1_r2(Gr, S)
    z = np.load(f"/home/shafa/sg_comp/jc_d175/{a.bb}/cap_real_voc/{x['id']}.npz"); nm = [str(v) for v in z["names"]]
    ref_s, ref_r = z["maps"][nm.index("u-|seed")].astype(np.float32), z["maps"][nm.index("u-|R2")].astype(np.float32)
    ds = float(np.abs(S[0].cpu().numpy().reshape(64, 64) - ref_s).max()); dr = float(np.abs(R2[0].cpu().numpy().reshape(64, 64) - ref_r).max())
    print(f"[lab76:repro:{a.bb}] {x['id']} {len(ms)} seed modules; max |diff| seed {ds:.2e}, R2 {dr:.2e} -> "
          f"{'PASS' if max(ds, dr) < 1e-3 else 'FAIL'}", flush=True)


# ---------------------------------------------------------------- scoring
def _score_one(job):
    import torch
    import torch.nn.functional as F
    f, mdir, odir = job
    o = Path(odir) / f.name
    if o.exists():
        return
    z = np.load(f); mk = np.load(Path(mdir) / f.name); t = mk["truth"].astype(bool); v = ~mk["ignore"].astype(bool)
    H, Wd = t.shape; keys = sorted(z.files); C = np.zeros((len(keys), 3), np.int64)
    for i, k in enumerate(keys):
        m = torch.from_numpy(z[k].astype(np.float32))[None, None]
        u = F.interpolate(m, size=(H, Wd), mode="bilinear", align_corners=False)[0, 0].numpy()
        u = (u - u.min()) / max(float(u.max() - u.min()), 1e-12) >= THR
        C[i] = ((u & t & v).sum(), (u & ~t & v).sum(), (~u & t & v).sum())
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, keys=np.array(keys), c=C); os.replace(tmp, o)


def score(a):
    import multiprocessing as mp
    import torch
    torch.set_num_threads(1)
    od = W / a.bb / "scores"; od.mkdir(parents=True, exist_ok=True)
    fs = sorted(f for f in (W / a.bb / "maps").glob("*.npz") if ".tmp" not in f.name)
    with mp.Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(_score_one, [(f, str(W / SET / "masks"), str(od)) for f in fs])):
            if i % 25 == 0:
                print(f"scored {i + 1} / {len(fs)}", flush=True)
    print(f"scored {len(fs)} items ({a.bb})", flush=True)


def load_scores(bb):
    X = {x["id"]: x for x in json.loads((W / SET / "items.json").read_text())}
    fs = sorted(f for f in (W / bb / "scores").glob("*.npz") if ".tmp" not in f.name)
    keys = None; rows = []; it = []
    for f in fs:
        z = np.load(f); k = [str(v) for v in z["keys"]]
        if keys is None:
            keys = k
        assert k == keys, f
        rows.append(z["c"]); it.append(X[f.stem])
    return keys, np.stack(rows), it


def miou(C, it, col=None):
    """class-macro mIoU over items (of column col)."""
    T = defaultdict(float); U = defaultdict(float)
    for c, x in zip(C, it):
        if col is not None and x["col"] != col:
            continue
        T[x["cls"]] += c[0]; U[x["cls"]] += c[0] + c[1] + c[2]
    v = [T[k] / U[k] for k in U if U[k] > 0]
    return float(np.mean(v)) if v else float("nan")


def select(a):
    L = ["# Run 76 stage A: ungated seed and graph on dev76 (`PLAN.md`)\n",
         "Class-macro mIoU at 0.55 on the 64 x 64 map (no filter, no gate). Score = mean of the VOC and COCO columns. "
         "Rule A: best score; run 75's configuration kept if within 0.010; ties to smaller t, input, module count.\n"]
    choice = {}
    for bb in a.bbs:
        if not (W / bb / "scores").exists():
            continue
        keys, C, it = load_scores(bb); ki = {k: i for i, k in enumerate(keys)}
        nv = sum(x["col"] == "voc" for x in it); nc = len(it) - nv
        rows = []
        for k in keys:
            if not k.startswith("R2|"):
                continue
            _, cf, fn, gn = k.split("|", 3) if bb != "sdxl" else (k.split("|")[0], k.split("|")[1], "|".join(k.split("|")[2:4]), k.split("|")[4])
            v, c = miou(C[:, ki[k]], it, "voc"), miou(C[:, ki[k]], it, "coco")
            t = int(cf.split("_")[0][1:]); px = int(cf.split("px")[1])
            nmod = len(fn.split("-")) if bb != "sdxl" else len(fn.split("|")[0].split("-")) + (10 if "all" in fn else 0)
            sd = miou(C[:, ki[f"seed|{cf}|{fn}"]], it, "voc"), miou(C[:, ki[f"seed|{cf}|{fn}"]], it, "coco")
            rows.append(dict(cf=cf, fn=fn, gn=gn, v=v, c=c, s=(v + c) / 2, t=t, px=px, nm=nmod, sv=sd[0], sc=sd[1]))
        rows.sort(key=lambda r: (-r["s"], r["t"], r["px"], r["nm"]))
        r75 = next(r for r in rows if (r["cf"], r["fn"], r["gn"]) == RUN75[bb]); best = rows[0]
        ch = r75 if r75["s"] >= best["s"] - 0.010 else best; choice[bb] = ch
        L += [f"\n## {bb} ({len(it)} items: {nv} VOC, {nc} COCO; {len(rows)} candidates)\n",
              f"Run 75 configuration: score {r75['s']:.3f} (rank {rows.index(r75) + 1}). Best: {best['s']:.3f}. "
              + ("**Chosen (rule A): " + f"{ch['cf']} · {ch['fn']} · graph {ch['gn']}**" if bb != "sd15" else "SD 1.5 is a control (not selected)."),
              "\n| # | t / input | seed modules | graph | VOC | COCO | score | seed only VOC / COCO |", "|---|---|---|---|---:|---:|---:|---|"]
        show = rows[:12] + ([r75] if rows.index(r75) >= 12 else [])
        for r in show:
            L.append(f"| {rows.index(r) + 1} | {r['cf']} | {r['fn']} | {r['gn']} | {r['v']:.3f} | {r['c']:.3f} | {r['s']:.3f} | {r['sv']:.3f} / {r['sc']:.3f} |"
                     + (" ← run 75" if r is r75 else ""))
        # by timestep / input, best family each
        L += ["\nBest candidate per t / input:\n", "| t / input | best seed modules · graph | score |", "|---|---|---:|"]
        seen = set()
        for r in rows:
            if r["cf"] not in seen:
                seen.add(r["cf"]); L.append(f"| {r['cf']} | {r['fn']} · {r['gn']} | {r['s']:.3f} |")
        # single modules (seed only) at the run 75 t / input
        cf = RUN75[bb][0]; sm = []
        for k in keys:
            if k.startswith(f"ca|{cf}|"):
                m = k.split("|", 2)[2]; v, c = miou(C[:, ki[k]], it, "voc"), miou(C[:, ki[k]], it, "coco"); sm.append((m, v, c))
        L += [f"\nSingle cross-attention modules, seed only, {cf}:\n", "| module | VOC | COCO | mean |", "|---|---:|---:|---:|"]
        for m, v, c in sorted(sm, key=lambda r: -(r[1] + r[2])):
            L.append(f"| `{m.replace('.attentions.', '.a').replace('.transformer_blocks.', '.b').removesuffix('.attn2')}` | {v:.3f} | {c:.3f} | {(v + c) / 2:.3f} |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"stageA{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
    (W / f"choice{a.tag}.json").write_text(json.dumps({k: {kk: v[kk] for kk in ("cf", "fn", "gn", "s")} for k, v in choice.items()}, indent=1))


# ---------------------------------------------------------------- stage B / C (gate at the chosen configuration)
def chosen(bb):
    c = json.loads((W / "choice.json").read_text())[bb]
    return c["cf"], c["fn"], c["gn"], int(c["cf"].split("_")[0][1:]), int(c["cf"].split("px")[1])


def gate_modules(bb, rec):
    return [m for m in rec.ca_order if bb != "sdxl" or ".transformer_blocks.0." in m]


def fit_path(bb):
    """profiles for the chosen (t, input): run 75's when its (t, input) was kept and its fit covers the gate modules."""
    import torch
    cf = chosen(bb)[0]; old = {"sd21": Path("/home/shafa/sg_comp/jc_sd21_47/ov42/fit.pt"), "sdxl": Path("/home/shafa/sg_comp/jc_d175/sdxl/ov42/fit.pt")}[bb]
    need = 16 if bb != "sdxl" else 11
    if cf == RUN75[bb][0] and len(torch.load(old, weights_only=False)["modules"]) >= need:
        return old, False
    return W / bb / "ov42" / "fit.pt", True


def patch_profiles(bb):
    """jc_ov42.dump on the chosen (t, input) with one gate module per transformer."""
    import jc_realvoc as R
    import jc_ov42 as O
    import jc_trio as T
    _, _, _, t, px = chosen(bb)

    def _load():
        pipe, rec, _ = load(bb); O.WORK = W / bb / "ov42"           # jc_sd21_47.setup() points O.WORK at run 47
        rec.ca_order = gate_modules(bb, rec); rec.ca_names = set(rec.ca_order); rec.pair = set(); return pipe, rec

    def _pass(pipe, rec, img, prompt, word):
        one_pass(bb, pipe, rec, img, prompt, word, t, px)
    global _RLOAD
    _RLOAD = _RLOAD or R.load; R.load = _load; R.one_pass = _pass
    if bb == "sdxl":
        import jc_d175 as D
        T.class_keys = D._xl_class_keys
    O.WORK = W / bb / "ov42"
    return O


def prof76(a):
    import jc_ov42 as O0
    _, refit = fit_path(a.bb)
    print(f"[lab76:B:{a.bb}] chosen {chosen(a.bb)[:3]}; profiles {'rebuilt' if refit else 'reused (run 75)'}", flush=True)
    if not refit:
        return
    src = json.loads((O0.WORK / "items_prof.json").read_text()); keep = [x for x in src["items"] if x["rank"] < 20]
    assert len(keep) == 1600
    d = W / a.bb / "ov42"; d.mkdir(parents=True, exist_ok=True); (d / "items_prof.json").write_text(json.dumps(dict(src, items=keep)))


def dump76(a):
    if not fit_path(a.bb)[1]:
        print("profiles reused; nothing to dump", flush=True); return
    O = patch_profiles(a.bb)
    O.dump(argparse.Namespace(shard=a.shard, num_shards=a.num_shards, max_items=a.limit, tag=""))


def fit76(a):
    import torch
    import torch.nn.functional as F
    fp, refit = fit_path(a.bb)
    if not refit:
        print("profiles reused; nothing to fit", flush=True); return
    O = patch_profiles(a.bb); M = O.M; torch.set_num_threads(a.workers)
    Pj = json.loads((O.WORK / "items_prof.json").read_text())
    fs = sorted(f for f in (O.WORK / "dump").glob("p*.npz") if not f.stem.endswith(".tmp"))
    assert a.smoke or len(fs) == len(Pj["items"]), (len(fs), len(Pj["items"]))
    mods = [str(x) for x in np.load(fs[0])["modules"]]; obj = defaultdict(list); neg = defaultdict(list)
    for f in fs:
        z = np.load(f); c = str(z["cls"]); r_ = int(z["rank"])
        for mi in range(len(mods)):
            obj[(c, mi)].append((r_, torch.from_numpy(z[f"o_{mi:02d}"]), int(z[f"ko_{mi:02d}"])))
        for k in z.files:
            if k.startswith("n_"):
                _, mi, wk = k.split("_"); neg[(O.CLS80[int(wk)], int(mi))].append(torch.from_numpy(z[k].astype(np.float32)))
    FIT = {"mo": {}, "neg": {}}; nneg = {}
    for (c, mi), L in obj.items():
        L.sort(key=lambda x: x[0]); sub = L[:20]; FIT["mo"][(c, mods[mi])] = sum(x[1] for x in sub) / sum(x[2] for x in sub)
    for (c, mi), parts in neg.items():
        X = F.normalize(torch.cat(parts), dim=1); C4, _, _ = M.cluster(X, 4); FIT["neg"][(c, mods[mi])] = {4: C4}; nneg[(c, mi)] = int(X.shape[0])
    torch.save({"fit": {"20": FIT}, "modules": mods, "npos": Pj["npos"], "nneg_photos": Pj["nneg"], "cfg": chosen(a.bb)[0]}, fp)
    print(f"fit ({a.bb}, {chosen(a.bb)[0]}): {len(fs)} photos; {len(mods)} modules; {len(obj)} object pairs; {len(neg)} negative pairs; "
          f"negative queries min {min(nneg.values()) if nneg else 0}", flush=True)


def consensus(gd, sel, side, top):
    """mean of the selected gates (bilinear to the top side) -> gate at every module side (area), as jc_gate36.consensus."""
    import torch.nn.functional as F
    u = [F.interpolate(gd[m].float().view(1, 1, math.isqrt(gd[m].numel()), -1), size=(top, top), mode="bilinear", align_corners=False)
         for m in sel]
    cb = sum(u) / len(u); out = {}
    for m, s in side.items():
        out[m] = (cb if s == top else F.interpolate(cb, size=(s, s), mode="area")).reshape(-1).clamp(0, 1)
    return out


def captureB(a):
    """dev76 (stage B: none, C-low, C-all; lab maps) or VOC val / COCO val2017 (stage C: run 75's format, gate from rule B)."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_realvoc as R
    import jc_ours44 as O44, jc_d166 as D66
    R37, M = O44.R37, O44.M
    cf, fn, gn, t, px = chosen(a.bb); pipe, rec, graphs = load(a.bb); Wm = R.word_map()
    if a.bb == "sdxl":
        import jc_d175 as D, jc_trio as T
        T.class_keys = D._xl_class_keys
    F20 = torch.load(fit_path(a.bb)[0], weights_only=False)["fit"]["20"]; P = M.to_dev({"mo": dict(F20["mo"]), "neg": dict(F20["neg"])})
    gm = gate_modules(a.bb, rec)
    if a.set == "dev76":
        X = json.loads((W / SET / "items.json").read_text()); out = W / a.bb / "mapsB"; arms = ("none", "C-low", "C-all")
    else:
        from jc_real44 import WORK as W44
        X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]]; out = W / a.bb / "final" / f"cap_real_{a.set}"
        arms = ("none", json.loads((W / "choiceB.json").read_text())[a.bb])
    X = X[a.shard::a.num_shards]; X = X[:a.limit] if a.limit else X; out.mkdir(parents=True, exist_ok=True); first = True
    for x in X:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter()
        key, word = O44.keyword(x["col"], x["name"], Wm) if a.set == "dev76" else O44.keyword(a.set, x["cls"], Wm)
        path = (O44.COCO / x["path"]) if (a.set == "coco") else ROOT / x["path"]
        one_pass(a.bb, pipe, rec, np.asarray(Image.open(path).convert("RGB")), f"A photograph of a {word}", word, t, px)
        side = {m: math.isqrt(rec.ca[m].numel()) for m in rec.ca_order}; top = max(side.values())
        ms = families(a.bb, side)[fn]; g = math.isqrt(rec.pair_qk[graphs[gn][0]][0].shape[1])
        with torch.no_grad():
            Q = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in gm}   # = jc_realvoc.qbar
            base = {m: gg for m, q in Q.items() if (gg := R37.g_mk4(P, key, m, q)) is not None}
            low = [m for m in base if side[m] < top]
            G = {"none": None, "C-low": consensus(base, low or list(base), {m: side[m] for m in ms}, top) if base else None,
                 "C-all": consensus(base, list(base), {m: side[m] for m in ms}, top) if base else None}
            S = []
            for arm in arms:
                s = 0
                for m in ms:
                    v = rec.ca[m].float() * (1 if G[arm] is None else G[arm][m])
                    s = s + F.interpolate(v.reshape(1, 1, side[m], side[m]), size=(g, g), mode="bilinear", align_corners=False)[0, 0]
                s = (s / len(ms)).reshape(-1); S.append((s - s.min()) / (s.max() - s.min()).clamp_min(1e-12))
            S = torch.stack(S); Gr = D66.graph([rec.pair_qk[m] for m in graphs[gn]]); _, R2 = D66.d1_r2(Gr, S); del Gr
        if first:
            print(f"[lab76:{'B' if a.set == 'dev76' else 'C'}:{a.bb}] {cf} · {fn} ({len(ms)} seed modules) · graph {gn} (grid {g}); "
                  f"gates {len(base)} of {len(gm)}, low {len(low)}; arms {arms}", flush=True); first = False
        if a.set == "dev76":
            d = {f"{p}|{arm}": to64(v[i], g).cpu().numpy().astype(np.float16) for p, v in (("seed", S), ("R2", R2)) for i, arm in enumerate(arms)}
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d)
        else:
            arr = np.stack([to64(v[i], g).float().cpu().numpy() for i in range(2) for v in (S, R2)])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in ("u-", "ours") for p in ("seed", "R2")]),
                     cls=x["cls"], miss=len(gm) - len(base), area=float(x["area"]))
        os.replace(tmp, o)
        print(f"[lab76:{a.bb}:{a.set}] {x['id']} {x.get('name', x['cls'])} {time.perf_counter() - t0:.1f}s", flush=True)
        rec.clear(); torch.cuda.empty_cache()


def scoreB(a):
    import multiprocessing as mp
    import torch
    torch.set_num_threads(1); od = W / a.bb / "scoresB"; od.mkdir(parents=True, exist_ok=True)
    fs = sorted(f for f in (W / a.bb / "mapsB").glob("*.npz") if ".tmp" not in f.name)
    with mp.Pool(a.workers) as p:
        list(p.imap_unordered(_score_one, [(f, str(W / SET / "masks"), str(od)) for f in fs]))
    print(f"scored {len(fs)} items (B, {a.bb})", flush=True)


def selectB(a):
    L = ["# Run 76 stage B: gate at the chosen configuration (dev76, `PLAN.md`)\n",
         "Class-macro mIoU at 0.55, no filter. Score = mean of VOC and COCO columns. Rule B: higher score; ≤ 0.010 keeps C-low.\n",
         "| Backbone | configuration | arm | seed VOC / COCO | R2 VOC | R2 COCO | score |", "|---|---|---|---|---:|---:|---:|"]
    ch = {}
    for bb in a.bbs:
        bk = a.bb_dir or bb; d = W / bk / "scoresB"
        if not d.exists():
            continue
        X = {x["id"]: x for x in json.loads((W / SET / "items.json").read_text())}
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name); it = [X[f.stem] for f in fs]
        Z = [np.load(f) for f in fs]; keys = [str(k) for k in Z[0]["keys"]]; C = np.stack([z["c"] for z in Z]); ki = {k: i for i, k in enumerate(keys)}
        sc = {}
        for arm in ("none", "C-low", "C-all"):
            v, c = miou(C[:, ki[f"R2|{arm}"]], it, "voc"), miou(C[:, ki[f"R2|{arm}"]], it, "coco"); sc[arm] = (v + c) / 2
            sv, sco = miou(C[:, ki[f"seed|{arm}"]], it, "voc"), miou(C[:, ki[f"seed|{arm}"]], it, "coco")
            L.append(f"| {bb} | {' · '.join(chosen(bb)[:3])} | {arm} | {sv:.3f} / {sco:.3f} | {v:.3f} | {c:.3f} | {sc[arm]:.3f} |")
        ch[bb] = "C-all" if sc["C-all"] > sc["C-low"] + 0.010 else "C-low"
        L.append(f"| | **chosen (rule B): {ch[bb]}** | | | | | |"
                 + (" both gates below none on dev76 |" if max(sc["C-low"], sc["C-all"]) < sc["none"] else ""))
    (OUT / f"stageB{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
    if not a.tag:
        (W / "choiceB.json").write_text(json.dumps(ch, indent=1))


def report(a):
    """run 75 rows (SD 1.5 settings) and run 76 rows (settings per backbone), as jc_d175.report."""
    import jc_score44 as S44
    from jc_ladder70 import Set
    VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
             "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    R75 = Path("/home/shafa/sg_comp/jc_d175")
    src = [("SD 1.5", "512", "fixed", Path("/home/shafa/sg_comp/jc_d173")), ("SD 2.1-base", "512", "SD 1.5 settings (run 75)", R75 / "sd21"),
           ("SD 2.1-base", "per backbone", "run 76", W / "sd21" / "final"), ("SDXL", "1024", "SD 1.5 settings (run 75)", R75 / "sdxl"),
           ("SDXL", "per backbone", "run 76", W / "sdxl" / "final")]
    cols = [("VOC val", "voc", None), ("COCO, 20 VOC classes", "coco", True), ("COCO, 60 other classes", "coco", False)]
    L = ["# Run 76 stage C: backbone table with settings per backbone (`PLAN.md`)\n",
         "Class-macro mIoU at 0.55 with the edge-aware filter (run 66's scorer). Run 76 settings: "
         + "; ".join(f"{bb}: {' · '.join(chosen(bb)[:3])}, gate {json.loads((W / 'choiceB.json').read_text())[bb]}" for bb in ("sd21", "sdxl")) + ".\n",
         "## 1. mIoU\n", "| Backbone | Input | Settings | Gate | " + " | ".join(c[0] for c in cols) + " | items |", "|---|---|---|---|" + "---:|" * 3 + "---|"]
    D = ["\n## 2. NEGATE − none [95%]\n", "| Backbone | Settings | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---|" * 3]
    for nm, px, st, d in src:
        if nm != "SD 1.5" and st == "run 76":
            px = chosen("sd21" if "2.1" in nm else "sdxl")[0]
        cells = {}
        for cn, s, sub in cols:
            Z = [np.load(f) for f in sorted((d / f"scores_real_{s}").glob("*.npz")) if ".tmp" not in f.name] if (d / f"scores_real_{s}").exists() else []
            Z = [z for z in Z if sub is None or (str(z["cls"]) in VOC20) == sub]
            if not Z:
                cells[cn] = None; continue
            S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
            g = lambda k: np.stack([at(z[k]) for z in Z])
            cells[cn] = (S.miou(g("u-|R2|g")), S.miou(g("ours|R2|g")), S.delta(g("ours|R2|g"), g("u-|R2|g")), len(Z))
        f = lambda v: "--" if v is None else f"{v:.3f}"
        L.append(f"| {nm} | {px} | {st} | none | " + " | ".join(f(c[0] if c else None) for c in cells.values()) + " | " + " / ".join(str(c[3]) if c else "0" for c in cells.values()) + " |")
        L.append("| | | | NEGATE | " + " | ".join(f(c[1] if c else None) for c in cells.values()) + " | |")
        D.append(f"| {nm} | {st} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*c[2]) if c else "--" for c in cells.values()) + " |")
    (OUT / f"result{a.tag}.md").write_text("\n".join(L + D) + "\n"); print("\n".join(L + D))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prof76", "dump76", "fit76", "captureB", "scoreB"):
        p = sp.add_parser(c); p.add_argument("--bb", required=True, choices=["sd21", "sdxl"])
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
        p.add_argument("--workers", type=int, default=16); p.add_argument("--smoke", action="store_true")
        p.add_argument("--set", default="dev76", choices=["dev76", "voc", "coco"])
    p = sp.add_parser("selectB"); p.add_argument("--bbs", nargs="+", default=["sd21", "sdxl"]); p.add_argument("--tag", default=""); p.add_argument("--bb-dir", default="")
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    sp.add_parser("items")
    p = sp.add_parser("capture"); p.add_argument("--bb", required=True, choices=list(PXS))
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("repro"); p.add_argument("--bb", required=True, choices=["sd21", "sdxl"])
    p = sp.add_parser("score"); p.add_argument("--bb", required=True, choices=list(PXS)); p.add_argument("--workers", type=int, default=16)
    p = sp.add_parser("select"); p.add_argument("--bbs", nargs="+", default=["sd15", "sd21", "sdxl"]); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"items": items, "capture": capture, "repro": repro, "score": score, "select": select, "prof76": prof76, "dump76": dump76,
     "fit76": fit76, "captureB": captureB, "scoreB": scoreB, "selectB": selectB, "report": report}[a.cmd](a)
