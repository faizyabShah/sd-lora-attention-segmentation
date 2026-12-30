"""Cityscapes exploration: NEGATE (run 118 method, run 117 reference photos) per class word on generated images,
SegFormer-B5 Cityscapes as pseudo ground truth; per-(image, class) binary IoU (classes listed for the image, >=1% area),
merged label maps and visual panels."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

# word -> Cityscapes train ids (pseudo truth); key / prompt word resolved at run time
CSW = {"road": [0], "sidewalk": [1], "building": [2], "wall": [3], "fence": [4], "traffic light": [6], "sign": [7],
       "tree": [8], "grass": [9], "sky": [10], "person": [11, 12], "car": [13], "truck": [14], "bus": [15], "train": [16],
       "motorbike": [17], "bicycle": [18], "pole": [5]}
EXTRA = {"pole": "/home/shafa/sg_comp/tmp/cs/fit_pole.pt"}
CSN = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation", "terrain", "sky",
       "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
PAL = np.array([[128,64,128],[244,35,232],[70,70,70],[102,102,156],[190,153,153],[153,153,153],[250,170,30],[220,220,0],[107,142,35],
                [152,251,152],[70,130,180],[220,20,60],[255,0,0],[0,0,142],[0,0,70],[0,60,100],[0,80,100],[0,0,230],[119,11,32]], np.uint8)
WCOL = {w: PAL[ids[0]] for w, ids in CSW.items()}


def segformer(paths, dev):
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    from PIL import Image
    name = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
    proc = SegformerImageProcessor.from_pretrained(name); m = SegformerForSemanticSegmentation.from_pretrained(name).to(dev).eval()
    out = {}
    for p in paths:
        im = Image.open(p).convert("RGB"); W, H = im.size
        x = proc(images=im.resize((W * 2, H * 2), Image.BICUBIC), return_tensors="pt", do_resize=False)["pixel_values"].to(dev)
        with torch.no_grad():
            lg = m(pixel_values=x).logits
            lg = torch.nn.functional.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False)
            pr = lg.softmax(1); conf, lab = pr.max(1)
        out[p] = (lab[0].cpu().numpy().astype(np.uint8), conf[0].cpu().numpy().astype(np.float16))
    del m; torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True, help="dir with PNGs and words.json {png: [words]}")
    ap.add_argument("--out", required=True); ap.add_argument("--thr", type=float, default=0.55); ap.add_argument("--fits", default="ref117")
    ap.add_argument("--allwords", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "src.json").write_text(json.dumps({"images": a.images}))
    import torch
    import jc_d118 as D18
    D, S93 = D18.D, D18.S93
    import jc_realvoc as R, jc_ours44 as O44, jc_score44 as S44
    from jc_d166 import guided
    from PIL import Image
    WJ = json.loads((Path(a.images) / "words.json").read_text()); paths = [str(Path(a.images) / k) for k in WJ]
    SF = segformer(paths, "cuda") if not a.limit else segformer(paths[:a.limit], "cuda")
    paths = paths[:a.limit] if a.limit else paths
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); st = S44.st
    def kw(w):
        if w in EXTRA:
            return w, w
        return O44.keyword("context", w, Wm) if w in O44.NEW else O44.keyword("coco", w, Wm)
    for w, f in EXTRA.items():
        if Path(f).exists():
            z = torch.load(f, weights_only=False); import jc_mneg as M_
            fits.head["mo"].update({k: v.to(M_.DEV) for k, v in z["mo"].items()}); fits.head["neg"].update({k: {4: v[4].to(M_.DEV)} for k, v in z["neg"].items()})
    keys = {k[0] for k in fits.head["mo"]}
    S92 = D.S92; _mm = S92.mm; REC = []
    def mm_rec(x):
        REC.append((float(x.max()), float(x.mean()), x.detach().float().cpu().numpy().copy())); return _mm(x)
    S92.mm = mm_rec
    rows = []
    for p in paths:
        t0 = time.perf_counter(); img = np.asarray(Image.open(p).convert("RGB")); H, Wd = img.shape[:2]; words = [w for w in CSW if w in keys] if a.allwords else WJ[Path(p).name]
        lab, conf = SF[p]; maps = {"n": {}, "ours": {}}; raw = {}; RAW = {"n": {}, "ours": {}}
        np.savez_compressed(out / f"{Path(p).stem}_sf.npz", lab=lab, conf=conf)
        for w in words:
            key, word = kw(w); assert key in keys, (w, key)
            REC.clear(); res = D.compute(pipe, rec, fits, img, key, word, ("n", "ours")); raw[w] = (REC[0][:2], REC[1][:2]); RAW["n"][w] = REC[0][2]; RAW["ours"][w] = REC[1][2]
            for arm in ("n", "ours"):
                v = st.up(st.mm(res[arm]["R2"].float().cpu().numpy().reshape(64, 64)), (H, Wd)); maps[arm][w] = guided(v, img)
        rec_ = {"img": Path(p).name}
        for arm in ("n", "ours"):
            St = np.stack([maps[arm][w] for w in words]); lm = St.argmax(0); mx = St.max(0)
            np.savez_compressed(out / f"{Path(p).stem}_{arm}.npz", maps=St.astype(np.float16), words=np.array(words),
                                raw=np.stack([RAW[arm][w].reshape(64, 64) for w in words]).astype(np.float32))
            for i, w in enumerate(words):
                gt = np.isin(lab, CSW[w]); pr_ = maps[arm][w] >= a.thr; pm = (lm == i) & (mx >= a.thr)
                area = float(gt.mean())
                inter, uni = float((gt & pr_).sum()), float((gt | pr_).sum()); i2, u2 = float((gt & pm).sum()), float((gt | pm).sum())
                rows.append(dict(img=Path(p).name, arm=arm, word=w, area=area, listed=w in WJ[Path(p).name],
                                 nmax=raw[w][0][0], nmean=raw[w][0][1], gmax=raw[w][1][0], gmean=raw[w][1][1], iou=inter / max(uni, 1), iou_merged=i2 / max(u2, 1),
                                 pred_area=float(pr_.mean())))
        # panel: image | SegFormer | NEGATE merged | no gate merged
        def colour(arm):
            St = np.stack([maps[arm][w] for w in words]); lm = St.argmax(0); mx = St.max(0); c = np.zeros_like(img)
            for i, w in enumerate(words):
                c[(lm == i) & (mx >= a.thr)] = WCOL[w]
            return c
        sf = PAL[lab]; sf[np.isin(lab, [5, 12]) == False] = sf[np.isin(lab, [5, 12]) == False]
        panel = np.concatenate([img, sf, colour("ours"), colour("n")], 1)
        Image.fromarray(panel).resize((panel.shape[1] // 2, panel.shape[0] // 2)).save(out / f"{Path(p).stem}_panel.jpg", quality=85)
        print(f"{Path(p).name} {len(words)} words {time.perf_counter() - t0:.1f}s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows))
    # summary: class-macro mean IoU over (image, word) items with pseudo-GT area >= 1%
    import collections
    for key_ in ("iou", "iou_merged"):
        for arm in ("n", "ours"):
            by = collections.defaultdict(list)
            for r in rows:
                if r["arm"] == arm and r["area"] >= 0.01:
                    by[r["word"]].append(r[key_])
            pc = {w: np.mean(v) for w, v in by.items()}
            print(f"{key_:10s} {arm:5s} class-macro {100 * np.mean(list(pc.values())):.1f} | " + " ".join(f"{w}:{100 * v:.0f}({len(by[w])})" for w, v in sorted(pc.items())))
    absent = [r for r in rows if r["arm"] == "ours" and r["area"] < 0.01]
    print(f"listed words with <1% pseudo-GT area: {len(absent) // 1} of {len(rows) // 2}: " + ", ".join(sorted({r['word'] for r in absent})))

if __name__ == "__main__":
    main()
