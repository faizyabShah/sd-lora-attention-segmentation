"""Run 140: what the gate does in the multi-class method, and label-free gate changes (dev / fresh train sets).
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
ARMS = ("cur", "oG", "oP", "oN", "oPN", "L", "IN", "IP", "INP", "g2", "g8", "JQ")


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
                hs = {m: S93.heads_split(U[m], Hh[m]) for m in s_}
                P.append({"key": key, "hs": hs, "s_": s_, "CA": CA, "A2": S92.graph(PQ[1:], 1.0).mean(0), "ms": ms, "side": side, "order": order, "Hh": Hh})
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

            def raw_gate(j, mo_fn=None, C_fn=None, gain=4.0, hsrc=None):
                x = P[j]; g = {}
                for m in x["s_"]:
                    mo = fits.head["mo"][(x["key"], m)]; C = fits.head["neg"][(x["key"], m)][4]
                    mo = mo_fn(m, mo) if mo_fn else mo; C = C_fn(m, C) if C_fn else C
                    g[m] = S93.g_multi((hsrc or x["hs"])[m], mo, C, gain)
                return g

            def gate_maps(j, g):
                x = P[j]
                if not x["s_"]:
                    return {m: torch.ones(x["side"][m] ** 2, device=R.DEV) for m in x["ms"]}, torch.ones(4096, device=R.DEV)
                Gm = L76.consensus(g, x["s_"], {m: x["side"][m] for m in x["ms"]}, 64)
                return Gm, L76.consensus(g, x["s_"], {"x": 64}, 64)["x"]

            def run(GG):                                   # GG: list of (Gm, G64) per word -> (walked [C+1, 4096], pre-walk S, G)
                B, JG, G = [], [], []
                for j, (Gm, G64) in enumerate(GG):
                    x = P[j]; ms = x["ms"]
                    B.append(S92.mm(sum(up64(x["CA"][m] * Gm[m].clamp(0, 1), x["side"][m]) for m in ms) / len(ms)))
                    JG.append(S92.mm(sum(up64(cols[m][j] * Gm[m].clamp(0, 1), x["side"][m]) for m in ms) / len(ms)) if TK[j] else None)
                    G.append(G64.clamp(0, 1))
                B = torch.stack(B); JG = torch.nan_to_num(torch.stack([JG[j] if TK[j] else B[j] for j in range(Cn)])); G = torch.stack(G)
                MB = torch.stack([S92.mm(v) for v in (B + JG) / 2]); S = sm(G * MB, 0.1) * MB
                W_ = [S92.mm(ers(P[j]["A2"], S92.mm(S[j])[None]))[0] for j in range(Cn)]
                bg = S92.mm(ers(P[0]["A2"], S92.mm(1 - G.max(0).values)[None]))[0]
                return torch.stack(W_ + [bg]), S, G

            res = {}
            cur = [gate_maps(j, raw_gate(j)) for j in range(Cn)]
            res["cur"] = run(cur)
            # ---- oracle (diagnostic) arms
            res["oG"] = run([({m: down(gtc[j], P[j]["side"][m]) for m in P[j]["ms"]}, gtc[j]) for j in range(Cn)])

            def in_pos(j, mask64, fallback):
                def f(m, mo):
                    s = P[j]["side"][m]; w = down(mask64, s) > 0.5
                    return P[j]["hs"][m][w].mean(0) if int(w.sum()) >= 2 else (fallback(m, mo) if fallback else mo)
                return f

            def in_neg(j, mask64):
                def f(m, C):
                    s = P[j]["side"][m]; w = down(mask64, s) < 0.5
                    X = F.normalize(P[j]["hs"][m][w], dim=1)
                    return M.cluster(X, 4)[0] if X.shape[0] >= 4 else C
                return f
            res["oP"] = run([gate_maps(j, raw_gate(j, mo_fn=in_pos(j, gtc[j], None))) for j in range(Cn)])
            res["oN"] = run([gate_maps(j, raw_gate(j, C_fn=in_neg(j, gtc[j]))) for j in range(Cn)])
            res["oPN"] = run([gate_maps(j, raw_gate(j, mo_fn=in_pos(j, gtc[j], None), C_fn=in_neg(j, gtc[j]))) for j in range(Cn)])
            # ---- label-free arms
            def listed(j):
                def f(m, C):
                    ex = [fits.head["mo"][(P[i]["key"], m)] for i in range(Cn) if i != j and P[i]["key"] != P[j]["key"] and fits.head["mo"].get((P[i]["key"], m)) is not None]
                    return torch.cat([C, torch.stack(ex)]) if ex else C
                return f
            res["L"] = run([gate_maps(j, raw_gate(j, C_fn=listed(j))) for j in range(Cn)])
            S0 = res["cur"][1]; Sn = torch.stack([S92.mm(v) for v in S0]); win = Sn.argmax(0)
            own = [((win == j) & (Sn[j] > 0.5)).float() for j in range(Cn)]

            def img_neg(j):
                def f(m, C):
                    s = P[j]["side"][m]; ex = []
                    for i in range(Cn):
                        if i == j:
                            continue
                        w = down(own[i], s) > 0.5
                        if int(w.sum()) >= 2:
                            ex.append(P[j]["hs"][m][w].mean(0))
                    return torch.cat([C, torch.stack(ex)]) if ex else C
                return f

            def img_pos(j):
                def f(m, mo):
                    s = P[j]["side"][m]; w = down(own[j], s) > 0.5
                    return (mo + P[j]["hs"][m][w].mean(0)) / 2 if int(w.sum()) >= 2 else mo
                return f
            res["IN"] = run([gate_maps(j, raw_gate(j, C_fn=img_neg(j))) for j in range(Cn)])
            res["IP"] = run([gate_maps(j, raw_gate(j, mo_fn=img_pos(j))) for j in range(Cn)])
            res["INP"] = run([gate_maps(j, raw_gate(j, mo_fn=img_pos(j), C_fn=img_neg(j))) for j in range(Cn)])
            res["g2"] = run([gate_maps(j, raw_gate(j, gain=2.0)) for j in range(Cn)])
            res["g8"] = run([gate_maps(j, raw_gate(j, gain=8.0)) for j in range(Cn)])
            JQ = []
            for j in range(Cn):
                g1 = raw_gate(j); g2_ = raw_gate(j, hsrc=hJ); JQ.append(gate_maps(j, {m: (g1[m] + g2_[m]) / 2 for m in g1}))
            res["JQ"] = run(JQ)
            assert set(res) == set(ARMS)
            save = {k: v[0].half().cpu().numpy() for k, v in res.items()}
            save.update({f"G_{k}": v[2].half().cpu().numpy() for k, v in res.items()})
        np.savez_compressed(o, cls=np.array(qcls), gt64=GT.half().cpu().numpy(), **save)
        torch.cuda.empty_cache()
        print(a.data, name, qcls, f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
