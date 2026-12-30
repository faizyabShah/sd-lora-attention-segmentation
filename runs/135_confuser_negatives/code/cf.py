"""Run 135: confuser negatives for the gate (label-free at inference; reference photos picked by captions, as now).
pick  (CPU)  for each VOC word w: confusers = top 4 COCO words by P(c mentioned | w mentioned) over all COCO train captions
             (run 42's caption rule). Photos: >= 2 captions mention c, no caption mentions w, not a run 117 reference photo;
             15 per confuser (seed 135).
dump  (GPU)  one pass per photo, prompt "A photograph of a <c>" (the photo's own object, as the current negative dump);
             w's attention read with run 42's absent-word keys; top 2% queries of the 4 gate modules stored.
fit   (CPU)  per (w, module): top 1% rows -> head features -> run 90's F rule (keep rows below the median positive
             similarity) -> 4 centroids.  -> cf/conf_neg.pt {(w, module): [4, D]}"""
import json, random, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
OUT = Path("/home/shafa/sg_comp/tmp/cs/cf")


def words():
    import jc_realvoc as R, jc_ours44 as O44
    from jc_real44 import VOC20
    Wm = R.word_map(); return sorted({O44.keyword("voc", c, Wm)[0] for c in VOC20})


def pick():
    import jc_ov42 as O
    caps = defaultdict(list)
    for x in json.loads((O.COCO / "annotations/captions_train2017.json").read_text())["annotations"]:
        caps[x["image_id"]].append(x["caption"])
    files = {x["id"]: x["file_name"] for x in json.loads((O.COCO / "annotations/captions_train2017.json").read_text())["images"]}
    ref = {int(x["img"]) for x in json.loads(Path("/home/shafa/sg_comp/jc_ref117/jobs.json").read_text())}
    men = {}                                                             # image -> {class: number of captions mentioning}
    for i, cs in caps.items():
        d = {}
        for c in O.CLS80:
            n = sum(O.mentions(s, c) for s in cs)
            if n:
                d[c] = n
        men[i] = d
    out = {}
    for w in words():
        hw = [i for i, d in men.items() if w in d]
        cnt = defaultdict(int)
        for i in hw:
            for c in men[i]:
                if c != w and not O.mentions(c, w) and not O.mentions(w, c):
                    cnt[c] += 1
        conf = sorted(cnt, key=lambda c: -cnt[c])[:4]; rng = random.Random(135); ph = []
        for c in conf:
            pool = sorted(i for i, d in men.items() if d.get(c, 0) >= 2 and w not in d and i not in ref); rng.shuffle(pool)
            ph += [{"img": i, "path": f"train2017/{files[i]}", "own": c} for i in pool[:15]]
        out[w] = {"confusers": {c: round(cnt[c] / len(hw), 3) for c in conf}, "photos": ph}
        print(w, out[w]["confusers"], len(ph), flush=True)
    OUT.mkdir(exist_ok=True); (OUT / "pick.json").write_text(json.dumps(out, indent=1))


def dump(shard, nsh):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_d118 as D18
    import jc_lab76 as L76, jc_ov42 as O, jc_trio as T, jc_realvoc as R
    S92 = D18.S92
    pipe, rec, _ = S92.backbone("sd15"); rec.pair = set(); Wm = R.word_map()
    low = [m for m in rec.ca_order if S92.side_of(m) < 64]; gm = [m for m in low if m.startswith("mid_block") or m.startswith("up_blocks.1.")]
    PK = json.loads((OUT / "pick.json").read_text()); K = T.class_keys({"pipe": pipe, "ca_modules": low}, sorted(set(O.CLS80)))
    jobs = sorted({(p["img"], p["path"], p["own"]) for w in PK for p in PK[w]["photos"]})[shard::nsh]
    need = defaultdict(set)
    for w in PK:
        for p in PK[w]["photos"]:
            need[p["img"]].add(w)
    od = OUT / "dump"; od.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for img, path, own in jobs:
            o = od / f"{img}_{own.replace(' ', '_')}.npz"
            if o.exists():
                continue
            pw = O.pword(own, Wm); L76.one_pass("sd15", pipe, rec, np.asarray(Image.open(O.COCO / path).convert("RGB")), f"A photograph of a {pw}", pw, 100, S92.PX)
            d = {"modules": np.array(gm)}
            for mi, m in enumerate(gm):
                q = F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1); N = q.shape[0]; d[f"H.{mi}"] = rec.q[m].shape[0]
                for w in need[img]:
                    d[f"n.{w}.{mi}"] = q[O.word_attn(rec, K, w, m).topk(max(1, round(0.02 * N))).indices].cpu().numpy().astype(np.float16)
            np.savez(o, **d); rec.clear()
    print("done", flush=True)


def fit():
    import torch
    import torch.nn.functional as F
    import jc_d118 as D18, jc_mneg as M
    S93 = D18.S93; fits = D18.D.Fits114(); PK = json.loads((OUT / "pick.json").read_text())
    REF = Path("/home/shafa/sg_comp/jc_ref117/sd15/t100"); J = json.loads(Path("/home/shafa/sg_comp/jc_ref117/jobs.json").read_text())
    mods = [str(v) for v in np.load(REF / "prof" / f"{J[0]['img']}.npz")["modules"]]
    out = {}
    for w in PK:
        files = [OUT / "dump" / f"{p['img']}_{p['own'].replace(' ', '_')}.npz" for p in PK[w]["photos"]]
        Z = [np.load(f) for f in files if f.exists()]
        gm = [str(v) for v in Z[0]["modules"]]
        for mi, m in enumerate(gm):
            mo = fits.head["mo"].get((w, m))
            if mo is None:
                continue
            H = int(Z[0][f"H.{mi}"]); N = S93.S92.side_of(m) ** 2; k = max(1, round(0.01 * N))
            X = F.normalize(S93.heads_split(torch.cat([torch.from_numpy(z[f"n.{w}.{mi}"][:k].astype(np.float32)) for z in Z]).to(M.DEV), H), dim=1)
            # positives (top 5% of stored rows on the word's own reference photos) for the F threshold
            mi_ref = mods.index(m); Pp = []
            for x in J:
                if x.get("pos42") == w or x.get("pos44") == w:
                    zz = np.load(REF / "prof" / f"{x['img']}.npz"); kk = f"p.{w}.{mi_ref:02d}"
                    if kk in zz.files:
                        Pp.append(torch.from_numpy(zz[kk][:max(1, round(0.05 * N))].astype(np.float32)))
            mon = F.normalize(mo.to(M.DEV), dim=0)
            tau = float((F.normalize(S93.heads_split(torch.cat(Pp).to(M.DEV), H), dim=1) @ mon).median())
            keep = (X @ mon) < tau; Xk = X[keep] if int(keep.sum()) >= 4 else X
            C, _, _ = M.cluster(Xk, 4); out[(w, m)] = C.cpu()
            if mi == 1:
                print(w, m, "rows", X.shape[0], "kept", int(keep.sum()), flush=True)
    torch.save(out, OUT / "conf_neg.pt")


if __name__ == "__main__":
    {"pick": lambda: pick(), "dump": lambda: dump(int(sys.argv[2]), int(sys.argv[3])), "fit": lambda: fit()}[sys.argv[1]]()
