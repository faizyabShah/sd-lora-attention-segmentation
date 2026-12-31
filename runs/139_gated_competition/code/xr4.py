"""Run 139 component ablation (descriptive, one capture): base, base_nw, mb, gb10, cm10, gm10, gm10_nw, ug; K = 1; --data real:voc|coco|context.
Run 139 full real sets: arms base / gm10 (frozen method) / cm10, K = 1; --data real:voc|coco|context.\nRun 139d: gate competition x seed competition on the mean (single + joint) seed.\nRun 139c: pre-walk competition variants (cXX = softmax over listed words of gated seeds / tau, times seed).\nRun 139b: gate x joint prompt (iSeg's shared softmax) on Context / VOC dev. One noise draw.
Per image: single-prompt pass per listed word (our gate + our seed + graph), then ONE joint pass with iSeg's text
"a photograph of w1 and w2 ... and other object and background, " (Context: no extra context words).
Arms (all walked with iSeg's walk 8 / 0.015 on the word's single-prompt graph; background row = walk of 1 - max gate):
  base    our single-prompt gated seed
  jg      joint column read at our modules (8/16/64), gated per module by the word's gate
  ju      same, ungated
  jig     iSeg read-out of the joint pass (16: 0.7, 32: 0.3, each map sum-normalised), times the word's 64-res gate
  jiu     iSeg read-out, ungated
  geo     sqrt(base * jg)
  comp    base seeds made to compete: per pixel softmax over listed words of base/0.1 (our own competition), times base
usage: xj.py --data ctx:dev|voc:v13 --out DIR --shard i/n"""
import json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from xc import ers
ROOT = Path("/home/shafa/sd-lora-attention-segmentation")


def items(data):
    kind, s = data.split(":")
    if kind == "real":                                                  # run 131's real sets: primary class list per image
        P = {}
        for x in json.loads(Path("/home/shafa/sg_comp/jc_real44/items.json").read_text())[s]:
            if x["primary"]:
                name = f"{int(x['img']):012d}" if s == "coco" else str(x["img"])
                p = ROOT / "datasets/coco2017" / x["path"] if s == "coco" else ROOT / x["path"]
                P.setdefault(name, [str(p), []])[1].append(x["cls"])
        return s, [(n, p, c) for n, (p, c) in sorted(P.items())]
    if kind in ("ctx", "coco"):
        return ("context" if kind == "ctx" else "coco"), [(x["img"], str(ROOT / x["path"]), x["cls"]) for x in json.loads(Path("/home/shafa/sg_comp/tmp/cs/ctxdev/sets.json").read_text())[s]]
    import os
    os.environ["VOCSET"] = s
    from voc_mc import ids100, VOC
    from PIL import Image
    from jc_real44 import VOC20
    out = []
    for iid in ids100():
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png"))
        out.append((iid, str(VOC / f"JPEGImages/{iid}.jpg"), [VOC20[k] for k in range(20) if (gt == k + 1).any()]))
    return "voc", out


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); si, sn = map(int, a.shard.split("/"))
    sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_d118 as D18
    D, S92, S93 = D18.D, D18.S92, D18.S93
    import jc_lab76 as L76, jc_sd94 as S4
    import jc_realvoc as R, jc_ours44 as O44
    from src.segmentation.attention_aggregation import find_token_subsequence
    kwset, IT = items(a.data)
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method(); side_of = S92.side_of
    up64 = lambda x, s: F.interpolate(x.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0].reshape(-1)

    def toks(prompt, word):
        ids = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
        return list(find_token_subsequence(ids, pipe.tokenizer(word, add_special_tokens=False)["input_ids"]))

    for n_, (name, path, qcls) in enumerate(IT):
        o = out / f"{name}.npz"
        if n_ % sn != si or o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(path).convert("RGB")); kws = [O44.keyword(kwset, q, Wm) for q in qcls]
        P = []
        with torch.no_grad():
            for key, word in kws:
                rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, 100, S92.PX)
                order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
                U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
                H = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}
                PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
                ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
                g = D.gates(fits, "ours", key, low, U, H); s_ = [m for m in sel if m in g]
                Gm = L76.consensus(g, s_, {m: side[m] for m in ms}, 64) if s_ else {}
                G64 = L76.consensus(g, s_, {"x": 64}, 64)["x"] if s_ else torch.ones(4096, device=R.DEV)
                seed = S92.mm(sum(up64(CA[m] * (Gm[m].clamp(0, 1) if m in Gm else 1), side[m]) for m in ms) / len(ms))
                seedu = S92.mm(sum(up64(CA[m], side[m]) for m in ms) / len(ms))
                A2 = S92.graph(PQ[1:], 1.0).mean(0)
                P.append({"seedu": seedu, "seed": seed, "G": G64, "A2": A2, "Gm": Gm, "ms": ms, "side": side, "order": order})
            words = [w for _, w in kws]; prompt = "a photograph of " + " and ".join(words) + " and other object and background, "
            TK = [toks(prompt, w) for w in words]
            rec.pair = set(); L76.one_pass(D.BB, pipe, rec, img, prompt, words[0], 100, S92.PX)
            pe, _ = pipe.encode_prompt(prompt=prompt, device=R.DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            order = P[0]["order"]; side = P[0]["side"]
            cols = {}
            for m in order:
                if side[m] not in (8, 16, 32, 64):
                    continue
                mod = pipe.unet.get_submodule(m); k = mod.to_k(pe.float())[0].view(77, mod.heads, -1).transpose(0, 1).float()
                pr = torch.cat([(rec.q[m][:, i:i + 1024] @ k.transpose(-1, -2) * rec.scale[m]).softmax(-1).mean(0) for i in range(0, rec.q[m].shape[1], 1024)])
                cols[m] = torch.stack([pr[:, t].mean(-1) if t else torch.zeros_like(pr[:, 0]) for t in TK])          # [C, N]
            rec.clear()
            Wl = {16: 0.7, 32: 0.3}; cnt = {s: sum(1 for m in cols if side[m] == s) for s in Wl}
            B = torch.stack([x["seed"] for x in P]); G = torch.stack([x["G"].clamp(0, 1) for x in P])
            JG = []
            for j, x in enumerate(P):
                ms, Gm = x["ms"], x["Gm"]
                JG.append(S92.mm(sum(up64(cols[m][j] * (Gm[m].clamp(0, 1) if m in Gm else 1), side[m]) for m in ms) / len(ms)))
            JG = torch.stack([JG[j] if TK[j] else B[j] for j in range(len(P))]); ntr = sum(1 for t in TK if not t)   # word cut by the 77-token limit: single-prompt seed
            JG = torch.nan_to_num(JG); MB = torch.stack([S92.mm(v) for v in (B + JG) / 2])
            Bu = torch.stack([x["seedu"] for x in P])
            JU = torch.stack([S92.mm(sum(up64(cols[m][j], P[j]["side"][m]) for m in P[j]["ms"]) / len(P[j]["ms"])) if TK[j] else Bu[j] for j in range(len(P))])
            JU = torch.nan_to_num(JU); MBu = torch.stack([S92.mm(v) for v in (Bu + JU) / 2])
            Gmax = G.max(0).values; bgs = S92.mm(1 - Gmax)
            cp = lambda X, t: (X / t).softmax(0) * X
            sm = lambda X, t: (X / t).softmax(0)
            SD = {"base": B, "mb": MB, "gb10": sm(G * B, 0.1) * B, "cm10": cp(MB, 0.1), "gm10": sm(G * MB, 0.1) * MB, "ug": cp(MBu, 0.1)}
            arms = {k: [S92.mm(ers(P[j]["A2"], S92.mm(v[j])[None]))[0] for j in range(len(P))] for k, v in SD.items()}
            bg = S92.mm(ers(P[0]["A2"], bgs[None]))[0]
            res = {k_: torch.stack(v + [bg]).half().cpu().numpy() for k_, v in arms.items()}
            for k in ("base", "gm10"):                                     # no walk: seed itself, unwalked background row
                res[k + "_nw"] = torch.stack([S92.mm(SD[k][j]) for j in range(len(P))] + [bgs]).half().cpu().numpy()
        np.savez_compressed(o, cls=np.array(qcls), **res)
        torch.cuda.empty_cache()
        print(a.data, name, qcls, f"{time.perf_counter() - t0:.1f}s", "truncated", ntr, flush=True)


if __name__ == "__main__":
    main()
