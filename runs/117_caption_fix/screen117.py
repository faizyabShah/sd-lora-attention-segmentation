# Run 117 dev screen (runs/117_caption_fix/PLAN.md): old vs new reference profiles, one capture per item, SD 1.5 adopted arm
# usage: python screen117.py <shard> <num_shards>  -> /home/shafa/sg_comp/jc_ref117/screen/<id>.npy  [2 (old,new), 3] (tp, fp, fn)
import sys, json, os, numpy as np
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
from pathlib import Path
from PIL import Image
import torch, torch.nn.functional as F
import jc_sd92 as S92, jc_sd93 as S93, jc_sd94 as S4, jc_sd112 as X12, jc_lab76 as L76, jc_ours44 as O44, jc_realvoc as R
import jc_d166 as D66, jc_score44 as S44

bb = "sd15"; shard, ns = int(sys.argv[1]), int(sys.argv[2])
OUT = Path("/home/shafa/sg_comp/jc_ref117/screen"); OUT.mkdir(parents=True, exist_ok=True)
DEV94 = Path("/home/shafa/sg_comp/jc_sd94/dev94")
I = [dict(x, set="dev94", maskdir=str(DEV94 / "masks")) for x in json.load(open(DEV94 / "items.json"))]
I += [dict(x, set="lab116c", maskdir=x.get("maskdir", "/home/shafa/sg_comp/lab116c/masks")) for x in json.load(open("/home/shafa/sg_comp/lab116c/items.json"))]
I = I[shard::ns]
c = X12.inc(bb); t = c["t"]; al = float(c["alpha"]); tau = float(c["tau"])
pipe, rec = S93.backbone(bb); Wm = R.word_map()
W93_OLD = S93.W
FITS = {"old": S4.Fits(bb, [c])}
S93.W = Path("/home/shafa/sg_comp/jc_ref117"); FITS["new"] = S4.Fits(bb, [c]); S93.W = W93_OLD
ARMS = ["old", "new"]

for x in I:
    o = OUT / f"{x['set']}_{x['id']}.npy"
    if o.exists():
        continue
    key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm); mk = np.load(Path(x["maskdir"]) / f"{x['id']}.npz")
    img = np.asarray(Image.open(S92.ROOT / x["path"]).convert("RGB")); pr = f"A photograph of a {word}"
    tr = mk["truth"].astype(bool); va = ~mk["ignore"].astype(bool)
    with torch.no_grad():
        rec.pair = set(S93.L_UP3); L76.one_pass(bb, pipe, rec, img, pr, word, t, S92.PX)
        order = list(rec.ca_order); side = {m: S92.side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
        sel = S4.sel_modules(c["src"], low); CA = {m: rec.ca[m].float().clone() for m in order}
        U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in sel}
        H = {m: rec.q[m].shape[0] for m in sel}; PQ = [rec.pair_qk[m] for m in S93.L_UP3]; rec.clear()
        ms = [m for m in order if side[m] in S92.res_set(c["fam"])]
        seeds = []
        for arm in ARMS:
            g = {m: S4.gate_one(FITS[arm], c, t, key, m, U[m], H[m]) for m in sel}; g = {m: v for m, v in g.items() if v is not None}
            G = L76.consensus(g, list(g), {m: side[m] for m in ms} | {"_64": 64}, 64) if g else None
            v = 0
            for m in ms:
                a_ = CA[m] if G is None else CA[m] * G[m] ** float(c["gamma"])
                v = v + F.interpolate(a_.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            seeds.append(S92.mm((v / len(ms)).reshape(-1)))
        rr = S92.r2(S92.graph(PQ, tau), torch.stack(seeds), al)
    st = S44.st; res = []
    for i in range(len(ARMS)):
        gv = D66.guided(st.up(st.mm(rr[i].reshape(64, 64).float().cpu().numpy()), tr.shape), img) >= 0.55
        res.append([(gv & tr & va).sum(), (gv & ~tr & va).sum(), (~gv & tr & va).sum()])
    np.save(o, np.array(res, np.int64)); torch.cuda.empty_cache()
print("done", shard, flush=True)
