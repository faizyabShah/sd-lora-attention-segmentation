#!/usr/bin/env python3
"""Runs 87 and 88 (runs/87_backbones_gen_goca/PLAN.md, runs/88_sdxl_gap/PLAN.md; env trdp): NEGATE on SD 1.5, SD 2.1-base
and SDXL with each backbone's paper settings (Table 4: SD 1.5 = run 66 real recipe; SD 2.1 = run 76; SDXL = run 79), on
real photos (run 44's VOC val and COCO val2017 items) and on the generated benchmarks' images (run 66's regenerated
VOC-Sim / COCO-Cap images, processed as photos: one noised pass at the backbone's t).

seeds --bb B --src S   one pass of backbone B per item: s_none (ungated) and s_gate (B's NEGATE gate), both min-maxed on
                       B's walk grid (64 x 64 for all three); raw = mean word probability before min-max.
                                                                   -> <W>/seeds_<B>/<S>/<id>.npz
walk --bb B --src S    one pass of backbone B per item (B's graph), the R2 walk (run 66 code) of all six seeds
                       {sd15, sd21, sdxl} x {none, gate} on B's graph; B's own seeds are recomputed and checked against
                       stage `seeds`.                               -> <W>/<B>/cap_{real|gen}_<set>/<id>.npz (run 66 format)
                       names "<seed backbone>-<n|g>|R2" and "<seed backbone>-<n|g>|seed".
score: run 66's scorer with D166_WORK=<W>/<B> D166_GUIDED=R2 D166_CRF= (real: --dom real; generated: --dom gen)
Sources S: voc, coco (real), gvoc, gcoco (generated).
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

W = Path(os.environ.get("BB87_WORK", "/home/shafa/sg_comp/jc_bb87"))
W66 = Path("/home/shafa/sg_comp/jc_d166")
BBS = ("sd15", "sd21", "sdxl")
SRCS = ("voc", "coco", "gvoc", "gcoco")


def items(src, a):
    if src in ("voc", "coco"):
        from jc_real44 import WORK as W44
        X = [x for x in json.loads((W44 / "items.json").read_text())[src] if x["primary"]]
    else:
        X = [{"id": f.stem, "gen": str(f)} for f in sorted((W66 / f"cap_gen_{src[1:]}").glob("*.npz")) if ".tmp" not in f.name]
    X = X[a.shard::a.num_shards]
    return X[:a.limit] if a.limit else X


def image_word(src, x, Wm):
    from PIL import Image
    import jc_ours44 as O44
    if src in ("voc", "coco"):
        key, word = O44.keyword(src, x["cls"], Wm)
        path = O44.COCO / x["path"] if src == "coco" else ROOT / x["path"]
        return np.asarray(Image.open(path).convert("RGB")), key, word, x["cls"]
    z = np.load(x["gen"]); cls = str(z["cls"]); key, word = O44.keyword("voc", cls, Wm)
    return z["image"], key, word, cls


class Backbone:
    """one pass -> (seeds [2, 4096] min-maxed: none, gate; graph pairs; raw mass; gates missing)"""

    def __init__(self, bb):
        import torch
        import jc_realvoc as R
        self.bb = bb; self.R = R
        if bb == "sd15":
            import jc_ours44 as O44
            self.pipe, self.rec = R.load(); P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
            self.P = O44.M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})
            self.w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=O44.DEV)
        elif bb == "sd21":
            import jc_lab76 as L76, jc_ours44 as O44
            self.L76 = L76; self.cf, self.fn, self.gn, self.t, self.px = L76.chosen("sd21")
            self.pipe, self.rec, self.graphs = L76.load("sd21")
            F20 = torch.load(L76.fit_path("sd21")[0], weights_only=False)["fit"]["20"]
            self.P = O44.M.to_dev({"mo": dict(F20["mo"]), "neg": dict(F20["neg"])}); self.gm = L76.gate_modules("sd21", self.rec)
            self.arm = json.loads((L76.W / "choiceB.json").read_text())["sd21"]; assert self.arm == "C-low"
        else:
            import jc_lab76 as L76, jc_lab78 as L78, jc_ours44 as O44
            self.L76, self.L78 = L76, L78
            self.pipe, self.rec, self.graphs = L76.load("sdxl")
            self.st = L78.St(); self.pipe.unet.set_attn_processor({n: L78.Proc(n.removesuffix(".processor"), self.st) for n in self.pipe.unet.attn_processors})
            self.P = O44.M.to_dev({k: dict(v) for k, v in torch.load(L78.W77 / "ov42" / "fit.pt", weights_only=False)["fit"]["20"].items()})
            arm = json.loads((L78.W77 / "choice.json").read_text())["arm"]; assert arm == "T5"
            self.gset = json.loads((L78.W77 / "sets.json").read_text())[arm]

    def run(self, img, key, word):
        import torch
        import torch.nn.functional as F
        import jc_ours44 as O44, jc_d166 as D66
        R, R37, G36, M = self.R, O44.R37, O44.G36, O44.M
        mm = lambda s: (s - s.min()) / (s.max() - s.min()).clamp_min(1e-12)
        prompt = f"A photograph of a {word}"
        with torch.no_grad():
            if self.bb == "sd15":
                rec = self.rec; R.one_pass(self.pipe, rec, img, prompt, word)
                Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
                base = {m: g for m, q in Q.items() if (g := R37.g_mk4(self.P, key, m, q)) is not None}
                L = G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}
                S = D66.mmb(torch.stack([R.make_seed(rec, self.w_u, None).float().reshape(-1),
                                         R.make_seed(rec, self.w_u, R37.powered(L, Q, 1.0)).float().reshape(-1)]))
                raw = float(np.mean([rec.ca[m].float().mean().item() for m in rec.ca_order])); miss = len(Q) - len(base)
                pairs = [rec.pair_qk[m] for m in D66.UP]
            elif self.bb == "sd21":
                L76, rec = self.L76, self.rec
                L76.one_pass("sd21", self.pipe, rec, img, prompt, word, self.t, self.px)
                side = {m: math.isqrt(rec.ca[m].numel()) for m in rec.ca_order}; top = max(side.values())
                ms = L76.families("sd21", side)[self.fn]; g = math.isqrt(rec.pair_qk[self.graphs[self.gn][0]][0].shape[1]); assert g == 64
                Q = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in self.gm}
                base = {m: gg for m, q in Q.items() if (gg := R37.g_mk4(self.P, key, m, q)) is not None}
                low = [m for m in base if side[m] < top]
                Gc = L76.consensus(base, low or list(base), {m: side[m] for m in ms}, top) if base else None
                S = []
                for G in (None, Gc):
                    s = 0
                    for m in ms:
                        v = rec.ca[m].float() * (1 if G is None else G[m])
                        s = s + F.interpolate(v.reshape(1, 1, side[m], side[m]), size=(g, g), mode="bilinear", align_corners=False)[0, 0]
                    S.append(mm((s / len(ms)).reshape(-1)))
                S = torch.stack(S); raw = float(np.mean([rec.ca[m].float().mean().item() for m in ms])); miss = len(self.gm) - len(base)
                pairs = [rec.pair_qk[m] for m in self.graphs[self.gn]]
            else:
                L76, L78, st, pipe = self.L76, self.L78, self.st, self.pipe
                import jc_d175 as D
                from src.segmentation.attention_aggregation import find_token_subsequence
                T, PX = 100, 1024; st.clear(); tok = pipe.tokenizer
                xx = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(R.DEV) / 127.5 - 1
                xx = F.interpolate(xx, size=(PX, PX), mode="bicubic", align_corners=False).clamp(-1, 1)
                z0 = pipe.vae.encode(xx.to(pipe.vae.dtype)).latent_dist.mean * pipe.vae.config.scaling_factor
                eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(R.NOISE_SEED)).to(R.DEV, z0.dtype)
                ac = pipe.scheduler.alphas_cumprod.to(R.DEV); zt = ac[T].sqrt() * z0 + (1 - ac[T]).sqrt() * eps
                pe, pooled = D._xl_embed(pipe, prompt); tid = torch.tensor([[PX, PX, 0, 0, PX, PX]], device=R.DEV, dtype=pe.dtype)
                pipe.unet(zt.to(pe.dtype), torch.tensor(T, device=R.DEV), encoder_hidden_states=pe,
                          added_cond_kwargs={"text_embeds": pooled, "time_ids": tid}, return_dict=False)
                ids = tok(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
                tgt = list(find_token_subsequence(ids, tok(word, add_special_tokens=False)["input_ids"]))
                side = {m: math.isqrt(st.pu[m].shape[0]) for m in st.pu}; low = [m for m in sorted(st.pu) if m.startswith(L76.XL_LOW)]
                assert len(low) == 60
                rawseed = sum(L78.up64(st.pu[m], side[m]) for m in low)[..., tgt].mean(-1) / len(low)
                su = mm(rawseed)
                Q = {m: F.normalize(st.q[m].permute(1, 0, 2).reshape(st.q[m].shape[1], -1), dim=-1) for m in self.gset}
                base = {m: g for m, q in Q.items() if (g := R37.g_mk4(self.P, key, m, q)) is not None}
                cb = (sum(F.interpolate(base[m].float().view(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                          for m in base) / len(base)).clamp(0, 1) if base else None
                S = torch.stack([su, mm(su * cb) if cb is not None else su]).reshape(2, -1)
                raw = float(rawseed.float().mean().item()); miss = len(self.gset) - len(base)
                pairs = [st.sa[m] for m in self.graphs["first"]]
        return S.float(), pairs, raw, miss

    def clear(self):
        import torch
        if self.bb == "sdxl":
            self.st.clear()
        else:
            self.rec.clear()
        torch.cuda.empty_cache()


def seeds(a):
    import jc_realvoc as R
    B = Backbone(a.bb); Wm = R.word_map(); out = W / f"seeds_{a.bb}" / a.src; out.mkdir(parents=True, exist_ok=True)
    for x in items(a.src, a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = image_word(a.src, x, Wm)
        S, pairs, raw, miss = B.run(img, key, word); del pairs
        arr = S.cpu().numpy().reshape(2, 64, 64); assert np.isfinite(arr).all()
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, s=arr.astype(np.float32), raw=raw, miss=miss, cls=cls, word=word)
        os.replace(tmp, o); B.clear()
        print(f"[bb87:seeds:{a.bb}:{a.src}] {x['id']} {cls} miss {miss} {time.perf_counter() - t0:.1f}s", flush=True)


def walk(a):
    import torch
    import jc_realvoc as R, jc_d166 as D66
    B = Backbone(a.bb); Wm = R.word_map(); dom = "real" if a.src in ("voc", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / a.bb / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True); worst = 0.0
    for x in items(a.src, a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = image_word(a.src, x, Wm)
        S, pairs, raw, miss = B.run(img, key, word)
        Z = {bb: np.load(W / f"seeds_{bb}" / a.src / f"{x['id']}.npz")["s"] for bb in BBS}
        d = float(np.abs(Z[a.bb].reshape(2, -1) - S.cpu().numpy()).max()); worst = max(worst, d)
        Sall = torch.from_numpy(np.concatenate([Z[bb].reshape(2, -1) for bb in BBS])).to(S.device).float()
        with torch.no_grad():
            Gr = D66.graph(pairs); _, R2 = D66.d1_r2(Gr, Sall); del Gr, pairs
        names = [f"{bb}-{g}" for bb in BBS for g in "ng"]
        arr = np.concatenate([Sall.cpu().numpy(), R2.float().cpu().numpy()]).reshape(-1, 64, 64); assert np.isfinite(arr).all()
        nm = [f"{n}|seed" for n in names] + [f"{n}|R2" for n in names]
        extra = {"cls": cls, "seedcheck": d}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, maps=arr.astype(np.float16), names=np.array(nm), **extra)
        os.replace(tmp, o); B.clear()
        print(f"[bb87:walk:{a.bb}:{a.src}] {x['id']} {cls} own-seed check {d:.1e} {time.perf_counter() - t0:.1f}s", flush=True)
    print(f"[bb87:walk:{a.bb}:{a.src}] worst own-seed |diff| vs stage seeds {worst:.1e}", flush=True)


def goca_items(a):
    """item lists for the GoCA driver (goca env has none of our modules): id, image path or run 66 file, word, class."""
    import jc_realvoc as R
    import jc_ours44 as O44
    Wm = R.word_map()
    for src in SRCS:
        a.shard, a.num_shards, a.limit = 0, 1, 0; L = []
        for x in items(src, a):
            if src in ("voc", "coco"):
                key, word = O44.keyword(src, x["cls"], Wm)
                L.append({"id": x["id"], "path": str(O44.COCO / x["path"] if src == "coco" else ROOT / x["path"]), "word": word,
                          "cls": x["cls"], "area": float(x["area"])})
            else:
                z = np.load(x["gen"]); cls = str(z["cls"]); key, word = O44.keyword("voc", cls, Wm)
                L.append({"id": x["id"], "gen": x["gen"], "word": word, "cls": cls})
        W.mkdir(parents=True, exist_ok=True); (W / f"goca_items_{src}.json").write_text(json.dumps(L))
        print(f"goca items {src}: {len(L)}; words e.g. {sorted({d['word'] for d in L})[:8]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("goca-items")
    for c in ("seeds", "walk"):
        p = sp.add_parser(c); p.add_argument("--bb", required=True, choices=BBS); p.add_argument("--src", required=True, choices=SRCS)
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); {"seeds": seeds, "walk": walk, "goca-items": goca_items}[a.cmd](a)
