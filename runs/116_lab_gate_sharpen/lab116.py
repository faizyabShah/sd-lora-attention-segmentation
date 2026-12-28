# Lab 116 (exploratory, owner asked 2026-12-28): cheap changes to the adopted SD 1.5 NEGATE (run 94 arm), on dev94
# development photos only (VOC train, Context train, COCO train: VOC classes and the 30 dev classes). Nothing is promoted
# from here: a lead is pre-registered as a run with fresh items.
# usage: python lab116.py <shard> <num_shards> [stride]  -> /home/shafa/sg_comp/lab116/res/<id>.npy  [variant, 3] (tp, fp, fn)
import sys, json, os, math, numpy as np
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
from pathlib import Path
from PIL import Image
import torch, torch.nn.functional as F
import jc_sd92 as S92, jc_sd93 as S93, jc_sd94 as S4, jc_sd112 as X12, jc_lab76 as L76, jc_ours44 as O44, jc_realvoc as R
import jc_d166 as D66, jc_score44 as S44

bb = "sd15"; shard, ns = int(sys.argv[1]), int(sys.argv[2]); stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1
DEVD = Path("/home/shafa/sg_comp/jc_sd94/dev94"); OUT = Path("/home/shafa/sg_comp/lab116/res"); OUT.mkdir(parents=True, exist_ok=True)
VAR = ["inc", "post05", "post1", "rsg_hard", "rsg_soft", "ggraph", "gam2", "lowseed", "flip", "noise2", "tta3", "inc_t0",
       "orc"]
json.dump(VAR, open(OUT.parent / "variants.json", "w"))
I = json.load(open(DEVD / "items.json"))[::stride][shard::ns]
c = X12.inc(bb); t = c["t"]; al = float(c["alpha"]); tau = float(c["tau"])
pipe, rec = S93.backbone(bb); fits = S4.Fits(bb, [c]); Wm = R.word_map()


def walk_r2(G, S, gate=None, soft=False):
    r = S92.mm(S92.walk(G, S, al))
    for _ in range(2):
        sup = (r >= 0.55).float()
        if gate is not None:
            sup = sup * gate if soft else sup * (gate >= 0.5).float()
        r = S92.mm(S92.walk(G, torch.maximum(S, sup), al))
    return r


def capture(img, word, pr, key, noise_seed=0):
    R.NOISE_SEED = noise_seed
    rec.pair = set(S93.L_UP3); L76.one_pass(bb, pipe, rec, img, pr, word, t, S92.PX); R.NOISE_SEED = 0
    order = list(rec.ca_order); side = {m: S92.side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
    sel = S4.sel_modules(c["src"], low); CA = {m: rec.ca[m].float().clone() for m in order}
    U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in sel}
    H = {m: rec.q[m].shape[0] for m in sel}; PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
    g = {m: S4.gate_one(fits, c, t, key, m, U[m], H[m]) for m in sel}; g = {m: v for m, v in g.items() if v is not None}
    ms = [m for m in order if side[m] in S92.res_set(c["fam"])]
    G = L76.consensus(g, list(g), {m: side[m] for m in ms} | {"_64": 64}, 64) if g else None
    Gr = S92.graph(PQ, tau)
    return CA, G, Gr, ms, side


def seed(CA, G, ms, side, gamma=1.0, only=None):
    v = 0; n = 0
    for m in ms:
        if only is not None and not only(side[m]):
            continue
        a_ = CA[m] if G is None else CA[m] * G[m] ** gamma
        v = v + F.interpolate(a_.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]; n += 1
    return S92.mm((v / n).reshape(-1))


for x in I:
    o = OUT / f"{x['id']}.npy"
    if o.exists():
        continue
    key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm); mk = np.load(DEVD / "masks" / f"{x['id']}.npz")
    img = np.asarray(Image.open(S92.ROOT / x["path"]).convert("RGB")); pr = f"A photograph of a {word}"
    tr = mk["truth"].astype(bool); va = ~mk["ignore"].astype(bool); out = {}
    with torch.no_grad():
        CA, G, Gr, ms, side = capture(img, word, pr, key)
        g64 = G["_64"] if G is not None else torch.ones(4096, device="cuda")
        s0 = seed(CA, G, ms, side)
        rr = S92.r2(Gr, torch.stack([s0, seed(CA, G, ms, side, 2.0), seed(CA, G, ms, side, only=lambda s: s < 64), seed(CA, None, ms, side)]), al)
        out["inc"], out["gam2"], out["lowseed"], out["inc_t0"] = rr[0], rr[1], rr[2], rr[3]
        out["post05"] = S92.mm(rr[0] * g64.sqrt()); out["post1"] = S92.mm(rr[0] * g64)
        out["rsg_hard"] = walk_r2(Gr, s0[None], g64[None])[0]; out["rsg_soft"] = walk_r2(Gr, s0[None], g64[None], soft=True)[0]
        Gg = Gr * g64[None, None, :]; Gg = Gg / Gg.sum(-1, keepdim=True).clamp_min(1e-8)
        out["ggraph"] = S92.r2(Gg, s0[None], al)[0]; del Gg, Gr
        # perfect gate: upper bound for reference
        tt_ = torch.from_numpy(tr.astype(np.float32)).cuda()[None, None]
        # flip pass
        CAf, Gf, Grf, _, _ = capture(np.ascontiguousarray(img[:, ::-1]), word, pr, key)
        rf = S92.r2(Grf, seed(CAf, Gf, ms, side)[None], al)[0].reshape(64, 64).flip(-1).reshape(-1); del Grf
        CAn, Gn, Grn, _, _ = capture(img, word, pr, key, noise_seed=1)
        rn = S92.r2(Grn, seed(CAn, Gn, ms, side)[None], al)[0]; del Grn
        out["flip"] = S92.mm((out["inc"] + rf) / 2); out["noise2"] = S92.mm((out["inc"] + rn) / 2); out["tta3"] = S92.mm((out["inc"] + rf + rn) / 3)
    st = S44.st; res = []
    for v in VAR:
        if v == "orc":            # per-item oracle threshold of inc (headroom reference only)
            m = st.up(st.mm(out["inc"].reshape(64, 64).float().cpu().numpy()), tr.shape); gm = D66.guided(m, img); best = None
            for th in np.arange(0.3, 0.81, 0.05):
                gv = gm >= th; r_ = [(gv & tr & va).sum(), (gv & ~tr & va).sum(), (~gv & tr & va).sum()]
                iou = r_[0] / max(sum(r_), 1)
                if best is None or iou > best[0]:
                    best = (iou, r_)
            res.append(best[1]); continue
        gv = D66.guided(st.up(st.mm(out[v].reshape(64, 64).float().cpu().numpy()), tr.shape), img) >= 0.55
        res.append([(gv & tr & va).sum(), (gv & ~tr & va).sum(), (~gv & tr & va).sum()])
    np.save(o, np.array(res, np.int64)); torch.cuda.empty_cache()
print("done", shard, flush=True)
