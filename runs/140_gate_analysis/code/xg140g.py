"""Run 140 round 7 (PLAN amendment 6): in-photo positives + in-photo background negatives, on top of LcPg8.
  WP8 repeat; B8 negatives += 2 centroids of pixels LcPg8's final map calls background; WPB8 WP + B; WP25B8 positives weight 0.25 + B.
Run 140 round 6 (PLAN amendment 5): positives, on top of LcPg8 (presence-weighted competition suppression, gain 8).
  RP8 retrieval positives (the 25% of the word's reference positives most similar to this photo's top-10% gated pixels) + LcPg8;
  RPc RP without suppression; TP8 profile = (ref + top-5% gated-attention pixels) / 2 + LcPg8; WP8 profile = (ref + pixels the
  word wins in LcPg8's final map) / 2 + LcPg8.
Run 140 round 5 (PLAN amendment 4): Lcg2 (fresh exception) + fixes. Competition-only listed suppression.
  Lcg2 / Lcg3 pairwise gain 2 / 3; LcPg2/4/8 presence-weighted: listed word i suppresses word j only where i's own gate is high
  (suppression = min(gate_j, pairwise_ji + 1 - gate_i)), pairwise gain 2 / 4 / 8.
Run 140 round 4 (PLAN amendment 3): refinements of Lc (listed-word suppression in the competition only).
  Lc repeat; Lch competition gate = (cur + Lmin) / 2; Lcg2 / Lcg1 pairwise gain 2 / 1; LcJQ joint-pass-averaged gate (JQ) + Lc on it.
Run 140 round 3 (PLAN amendment 2): where / how the listed-word suppression acts, and a 32-res gate source.
  Lmin as round 2; Lc Lmin gate in the competition only (seeds use cur); Lg2 pairwise gain 2; LA area-asymmetric Lmin (word j is
  suppressed by listed word i only if j's gate area > i's: the larger region yields); LAc LA in the competition only;
  S32 gate consensus over 8+up16 + the three 32-res up modules.
Run 140 round 2 (PLAN amendment 1): positive changes + suppress-only listed negatives; same pipeline as round 1.
  mo10  profile from the top-10% queries; P2 / P4 max over 2 / 4 positive prototypes; Lmin min(gate, pairwise gate vs each
  listed word's profile); P4Lmin, mo10Lmin combinations.
Run 140: what the gate does in the multi-class method, and label-free gate changes (dev / fresh train sets).
Every arm is run 139's gm10 pipeline (gated seed + gated joint column -> gated competition tau 0.1 -> iSeg walk; isg decoder)
with ONLY the gate changed (the gate is used in the seeds, the joint column and the competition, as in gm10).

Gate (paper 2, run 94): per class c and module m, profile mo (mean head-split query of c's pixels in reference photos),
negatives C4 (4 centroids of false activations on photos without c); g = sigmoid(4 * projection on mo - nearest negative);
consensus over the 8+up16 modules.

Diagnostic arms (use ground truth; never a method):
  cur   current gate (= gm10)
  oG    perfect gate: the class's ground-truth area fraction at each resolution
  oP    in-image positive profile: mean query over the class's true pixels in THIS photo, current negatives
  oN    current profile, in-image negatives: centroids of this photo's queries off the class
  oPN   both
Label-free arms:
  L     listed negatives: the other listed words' profiles added to the negative set
  IN    in-image negatives: mean query of pixels another listed word wins (cur gm10, before walk, > 0.5) added to negatives
  IP    in-image positives: profile = (mo + mean query of pixels the word wins, > 0.5) / 2
  INP   IN + IP
  g2/g8 gate sharpness (sigmoid gain) 2 / 8 instead of 4
  JQ    gate = mean of the single-prompt gate and the same gate on the joint-prompt pass's queries
Saves per image: every arm's walked maps (+ background row) and 64-res gates, ground-truth fractions at 64 (scoring only).
usage: xg.py --data ctx:dev|voc:v13|coco:coco_dev --out DIR --shard i/n"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from xc import ers
from xj3 import items
ROOT = Path("/home/shafa/sd-lora-attention-segmentation")
ARMS = ("cur", "LcPg8", "WP8", "B8", "WPB8", "WP25B8")


def gt_frac(kind, name, qcls):
    """ground truth -> area fractions at 64 x 64 for each listed class (+ ignore); scoring / diagnostics only."""
    import torch, torch.nn.functional as F
    from PIL import Image
    sys.path.insert(0, str(ROOT / "scripts"))
    import jc_score44 as S
    CL = json.load(open("/home/shafa/sg_comp/jc_real44/items.json"))["classes"][kind]
    if kind == "coco":
        z = np.load(f"/home/shafa/sg_comp/tmp/cs/ctxdev/coco/{name}.npz"); g = z["g"].astype(np.int64); g[~z["valid"]] = 255
    else:
        g = np.asarray(Image.open((S.CTX_SEG if kind == "context" else S.VOC_SEG) / f"{name}.png")).astype(np.int64)
    oh = np.stack([g == CL.index(c) + 1 for c in qcls] + [g == 255]).astype(np.float32)
    return F.interpolate(torch.from_numpy(oh)[None], size=(64, 64), mode="area")[0]            # [C + 1, 64, 64]


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); si, sn = map(int, a.shard.split("/"))
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_d118 as D18
    D, S92, S93 = D18.D, D18.S92, D18.S93
    import jc_lab76 as L76, jc_sd94 as S4, jc_mneg as M
    import jc_realvoc as R, jc_ours44 as O44
    from src.segmentation.attention_aggregation import find_token_subsequence
    kwset, IT = items(a.data)
    PF = {}
    RAWP = {}
    for p in sorted(Path("/home/shafa/sg_comp/tmp/cs/xg140/posfit").glob("raw_m*.pt")):
        RAWP.update({kk: v.float().to(R.DEV) for kk, v in torch.load(p, weights_only=False).items()})
    for p in sorted(Path("/home/shafa/sg_comp/tmp/cs/xg140/posfit").glob("m*.pt")):
        for k, d in torch.load(p, weights_only=False).items():
            PF.setdefault(k, {}).update({kk: v.to(R.DEV) for kk, v in d.items()})
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method(); side_of = S92.side_of
    up64 = lambda x, s: F.interpolate(x.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0].reshape(-1)
    down = lambda x64, s: F.interpolate(x64.reshape(1, 1, 64, 64), size=(s, s), mode="area").reshape(-1)
    sm = lambda X, t: (X / t).softmax(0)

    def toks(prompt, word):
        ids = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
        return list(find_token_subsequence(ids, pipe.tokenizer(word, add_special_tokens=False)["input_ids"]))

    for n_, (name, path, qcls) in enumerate(IT):
        o = out / f"{name}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(path).convert("RGB")); kws = [O44.keyword(kwset, q, Wm) for q in qcls]
        GT = gt_frac(kwset, name, qcls).to(R.DEV); gtc = GT[:-1].reshape(len(qcls), -1)            # [C, 4096] true-area fraction
        P = []
        with torch.no_grad():
            for key, word in kws:
                rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, 100, S92.PX)
                order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
                U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
                Hh = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}
                PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
                ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
                s_ = [m for m in sel if fits.head["mo"].get((key, m)) is not None and fits.head["neg"].get((key, m)) is not None]
                s32 = s_ + [m for m in low if m.startswith("up_blocks.2") and fits.head["mo"].get((key, m)) is not None and fits.head["neg"].get((key, m)) is not None]
                hs = {m: S93.heads_split(U[m], Hh[m]) for m in s32}
                P.append({"key": key, "hs": hs, "s_": s_, "s32": s32, "CA": CA, "A2": S92.graph(PQ[1:], 1.0).mean(0), "ms": ms, "side": side, "order": order, "Hh": Hh})
            words = [w for _, w in kws]; prompt = "a photograph of " + " and ".join(words) + " and other object and background, "
            TK = [toks(prompt, w) for w in words]
            rec.pair = set(); L76.one_pass(D.BB, pipe, rec, img, prompt, words[0], 100, S92.PX)
            pe, _ = pipe.encode_prompt(prompt=prompt, device=R.DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            order = P[0]["order"]; side = P[0]["side"]; cols = {}
            for m in order:
                if side[m] not in (8, 16, 32, 64):
                    continue
                mod = pipe.unet.get_submodule(m); k = mod.to_k(pe.float())[0].view(77, mod.heads, -1).transpose(0, 1).float()
                pr = torch.cat([(rec.q[m][:, i:i + 1024] @ k.transpose(-1, -2) * rec.scale[m]).softmax(-1).mean(0) for i in range(0, rec.q[m].shape[1], 1024)])
                cols[m] = torch.stack([pr[:, t].mean(-1) if t else torch.zeros_like(pr[:, 0]) for t in TK])
            hJ = {m: S93.heads_split(F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1), rec.q[m].shape[0])
                  for m in set().union(*[x["s_"] for x in P])}
            rec.clear()
            Cn = len(P)

            def raw_gate(j, mo_fn=None, C_fn=None, gain=4.0, hsrc=None, mods=None):
                x = P[j]; g = {}
                for m in (mods or x["s_"]):
                    mo = fits.head["mo"][(x["key"], m)]; C = fits.head["neg"][(x["key"], m)][4]
                    mo = mo_fn(m, mo) if mo_fn else mo; C = C_fn(m, C) if C_fn else C
                    g[m] = S93.g_multi((hsrc or x["hs"])[m], mo, C, gain)
                return g

            def gate_maps(j, g):
                x = P[j]; sl = [m for m in g]
                if not sl:
                    return {m: torch.ones(x["side"][m] ** 2, device=R.DEV) for m in x["ms"]}, torch.ones(4096, device=R.DEV)
                Gm = L76.consensus(g, sl, {m: x["side"][m] for m in x["ms"]}, 64)
                return Gm, L76.consensus(g, sl, {"x": 64}, 64)["x"]

            def run(GG, GC=None):                          # GG: list of (Gm, G64) per word; GC: other gates for the competition only
                B, JG, G = [], [], []
                for j, (Gm, G64) in enumerate(GG):
                    x = P[j]; ms = x["ms"]
                    B.append(S92.mm(sum(up64(x["CA"][m] * Gm[m].clamp(0, 1), x["side"][m]) for m in ms) / len(ms)))
                    JG.append(S92.mm(sum(up64(cols[m][j] * Gm[m].clamp(0, 1), x["side"][m]) for m in ms) / len(ms)) if TK[j] else None)
                    G.append(G64.clamp(0, 1))
                B = torch.stack(B); JG = torch.nan_to_num(torch.stack([JG[j] if TK[j] else B[j] for j in range(Cn)])); G = torch.stack(G)
                MB = torch.stack([S92.mm(v) for v in (B + JG) / 2])
                if GC is not None:
                    G = torch.stack([g64.clamp(0, 1) for _, g64 in GC])
                S = sm(G * MB, 0.1) * MB
                W_ = [S92.mm(ers(P[j]["A2"], S92.mm(S[j])[None]))[0] for j in range(Cn)]
                bg = S92.mm(ers(P[0]["A2"], S92.mm(1 - G.max(0).values)[None]))[0]
                return torch.stack(W_ + [bg]), S, G

            res = {}
            g0 = [raw_gate(j) for j in range(Cn)]; cur = [gate_maps(j, g0[j]) for j in range(Cn)]
            res["cur"] = run(cur)
            area = [float(cur[j][1].clamp(0, 1).mean()) for j in range(Cn)]

            def lmin(j, g, gain=4.0, who=None):            # min(gate, pairwise gate vs each listed profile); who: which listed words may suppress j
                x = P[j]; out_ = {}
                for m, v in g.items():
                    mo = fits.head["mo"][(x["key"], m)]
                    ex = [fits.head["mo"][(P[i]["key"], m)] for i in range(Cn) if i != j and P[i]["key"] != x["key"] and (who is None or who(i))
                          and fits.head["mo"].get((P[i]["key"], m)) is not None]
                    out_[m] = torch.minimum(v, torch.stack([S93.g_multi(x["hs"][m], mo, e[None], gain) for e in ex]).min(0).values) if ex else v
                return out_
            def lminP(j, g, gain, pres):                   # presence-weighted listed suppression (round 5); pres: per-word module gates
                x = P[j]; out_ = {}
                for m, v in g.items():
                    mo = fits.head["mo"][(x["key"], m)]; sup = []
                    for i in range(Cn):
                        if i == j or P[i]["key"] == x["key"] or fits.head["mo"].get((P[i]["key"], m)) is None or m not in pres[i]:
                            continue
                        p = S93.g_multi(x["hs"][m], mo, fits.head["mo"][(P[i]["key"], m)][None], gain)
                        sup.append((p + 1 - pres[i][m].clamp(0, 1)).clamp(max=1))
                    out_[m] = torch.minimum(v, torch.stack(sup).min(0).values) if sup else v
                return out_
            res["LcPg8"] = run(cur, GC=[gate_maps(j, lminP(j, g0[j], 8.0, g0)) for j in range(Cn)])
            seedm = lambda j, m: P[j]["CA"][m] * cur[j][0][m].clamp(0, 1)          # module-res gated attention of word j

            def rp(j):                                     # retrieval positives: reference positives most like this photo's top gated pixels
                def f(m, mo):
                    Rm = RAWP.get((P[j]["key"], m))
                    if Rm is None:
                        return mo
                    a_ = seedm(j, m); Q = P[j]["hs"][m][a_.topk(max(1, int(0.1 * a_.numel()))).indices]
                    sc = (Rm @ Q.T).max(1).values
                    return Rm[sc.topk(max(1, int(0.25 * Rm.shape[0]))).indices].mean(0)
                return f

            def tp(j):                                     # in-photo positives: top-5% gated-attention pixels (the reference definition)
                def f(m, mo):
                    a_ = seedm(j, m); return (mo + P[j]["hs"][m][a_.topk(max(2, int(0.05 * a_.numel()))).indices].mean(0)) / 2
                return f
            Wl = torch.stack([S92.mm(v) for v in res["LcPg8"][0][:Cn]]); amx = Wl.argmax(0); mx = Wl.max(0).values; fg = mx > (1 - mx) ** 2

            def wp(j):                                     # in-photo positives: pixels the word wins in LcPg8's final (walked, decoded) map
                own_ = ((amx == j) & fg).float()

                def f(m, mo):
                    w = down(own_, P[j]["side"][m]) > 0.5
                    return (mo + P[j]["hs"][m][w].mean(0)) / 2 if int(w.sum()) >= 2 else mo
                return f
            bgl = (~fg).float()

            def wpw(j, w_):                                # in-photo positives with weight w_: (1 - w_) ref + w_ won-pixel mean
                own_ = ((amx == j) & fg).float()

                def f(m, mo):
                    w = down(own_, P[j]["side"][m]) > 0.5
                    return (1 - w_) * mo + w_ * P[j]["hs"][m][w].mean(0) if int(w.sum()) >= 2 else mo
                return f

            def bneg(j):                                   # in-photo background negatives: pixels LcPg8's final map calls background
                def f(m, C):
                    w = down(bgl, P[j]["side"][m]) > 0.5
                    if int(w.sum()) < 4:
                        return C
                    X = F.normalize(P[j]["hs"][m][w], dim=1)
                    return torch.cat([C, M.cluster(X, 2)[0]])
                return f
            for nm, mo_f, c_f in (("WP8", lambda j: wpw(j, 0.5), None), ("B8", None, bneg), ("WPB8", lambda j: wpw(j, 0.5), bneg), ("WP25B8", lambda j: wpw(j, 0.25), bneg)):
                gP = [raw_gate(j, mo_fn=mo_f(j) if mo_f else None, C_fn=c_f(j) if c_f else None) for j in range(Cn)]; mP = [gate_maps(j, gP[j]) for j in range(Cn)]
                res[nm] = run(mP, GC=[gate_maps(j, lminP(j, gP[j], 8.0, gP)) for j in range(Cn)])
            assert set(res) == set(ARMS)
            save = {k: v[0].half().cpu().numpy() for k, v in res.items()}
            save.update({f"G_{k}": v[2].half().cpu().numpy() for k, v in res.items()})
        np.savez_compressed(o, cls=np.array(qcls), gt64=GT.half().cpu().numpy(), **save)
        torch.cuda.empty_cache()
        print(a.data, name, qcls, f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
