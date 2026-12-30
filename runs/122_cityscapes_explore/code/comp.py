"""Region relabelling: presence filter (CLIP mask crop, tau) -> things-first merge -> connected components; each component
(and each unlabelled component, optionally) is classified by CLIP among the queried names; relabel when CLIP prefers another
queried word by > margin. CLIP logits per component cached per (dir, mode, tau). Scored vs SegFormer (scoring only)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from pres import load, scores, truth, merge, Acc, WORDS, IDX
from clipfeat import NAMES, TEMPL, crops

MIN = 0.002


class Clip:
    def __init__(s, name="openai/clip-vit-large-patch14"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        s.torch = torch; s.dev = "cuda" if torch.cuda.is_available() else "cpu"
        s.M = CLIPModel.from_pretrained(name).to(s.dev).eval(); s.P = CLIPProcessor.from_pretrained(name)
        with torch.no_grad():
            T = []
            for w in WORDS:
                t = s.P(text=[tp.format(NAMES[w]) for tp in TEMPL], return_tensors="pt", padding=True).to(s.dev)
                e = s.M.get_text_features(**t); e = e / e.norm(dim=-1, keepdim=True); e = e.mean(0); T.append(e / e.norm())
            s.T = torch.stack(T)
    def __call__(s, ims):
        from PIL import Image
        if not ims:
            return np.zeros((0, len(WORDS)), np.float32)
        with s.torch.no_grad():
            x = s.P(images=[Image.fromarray(i) for i in ims], return_tensors="pt").to(s.dev)
            e = s.M.get_image_features(**x); e = e / e.norm(dim=-1, keepdim=True)
            return (100 * e @ s.T.T).cpu().numpy()


def comps(L):
    out = []
    for k in np.unique(L):
        cc, n = ndimage.label(L == k)
        for j in range(1, n + 1):
            m = cc == j
            if m.mean() >= MIN:
                out.append((int(k), m))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dirs", required=True); ap.add_argument("--mode", default="all")
    ap.add_argument("--tau", type=float, default=0.05); ap.add_argument("--margins", default="9,0.5,0.3,0.2,0.1,0.0")
    ap.add_argument("--fill", default="no,0.5,0.7"); ap.add_argument("--verbose", action="store_true"); ap.add_argument("--panels", default="")
    a = ap.parse_args(); clip = None; data = []
    for d in a.dirs.split(","):
        d = Path(d); R, C = load(d); src = Path(json.loads((d / "src.json").read_text())["images"])
        cache = d / f"comp_{a.mode}_{a.tau}.npz"; CC = dict(np.load(cache, allow_pickle=True)["c"].item()) if cache.exists() else {}
        new = False
        for f in sorted(d.glob("*_ours.npz")):
            stem = f.name[:-len("_ours.npz")]; img = f"{stem}.png"; z = np.load(f); ws = [str(w) for w in z["words"]]; M = z["maps"].astype(np.float32)
            sel = [i for i, w in enumerate(ws) if a.mode == "all" or R[(img, w)].get("listed")]
            sc = scores(R, C, img, [ws[i] for i in sel], "mask"); keep = [i for i in sel if sc[ws[i]] >= a.tau]
            L = merge(M, ws, keep); cs = comps(L)
            if img not in CC:
                if clip is None:
                    clip = Clip()
                from PIL import Image
                im = np.asarray(Image.open(src / img).convert("RGB")); CC[img] = clip([crops(im, m)[0] for _, m in cs]); new = True
            data.append((img, ws, sel, keep, L, cs, CC[img], truth(np.load(d / f"{stem}_sf.npz")["lab"]), src))
        if new:
            np.savez_compressed(cache, c=np.array(CC, dtype=object))
    best = None
    for fill in a.fill.split(","):
        for mg in [float(x) for x in a.margins.split(",")]:
            A = Acc(); outs = {}
            for img, ws, sel, keep, L, cs, lg, T, src in data:
                cand = [IDX[ws[i]] for i in keep]; allq = [IDX[ws[i]] for i in sel]; O = L.copy()
                for (k, m), l in zip(cs, lg):
                    if k == 255:
                        if fill == "no" or not cand:
                            continue
                        q = cand; e = np.exp(l[q] - l[q].max()); p = e / e.sum(); j = int(p.argmax())
                        if p[j] >= float(fill):
                            O[m] = q[j]
                        continue
                    q = cand; e = np.exp(l[q] - l[q].max()); p = e / e.sum(); j = int(p.argmax())
                    if q[j] != k and p[j] - p[q.index(k)] > mg:
                        O[m] = q[j]
                A.add(O, T); outs[img] = O
            m, pc = A.res()
            print(f"{a.mode} tau {a.tau} fill {fill:3s} margin {mg:.2f} mIoU {m:.1f}" + (" | " + " ".join(f"{w}:{100 * v:.0f}" for w, v in pc.items()) if a.verbose else ""), flush=True)
            if best is None or m > best[0]:
                best = (m, fill, mg, outs)
    print("best", best[:3])
    if a.panels:
        from seg import PAL, CSW
        from PIL import Image
        P = np.zeros((256, 3), np.uint8)
        for w in WORDS:
            P[IDX[w]] = PAL[CSW[w][0]]
        for img, ws, sel, keep, L, cs, lg, T, src in data[: int(a.panels)]:
            im = np.asarray(Image.open(src / img).convert("RGB"))
            row = np.concatenate([im, P[T], P[L], P[best[3][img]]], 1)
            Image.fromarray(row).resize((row.shape[1] // 2, row.shape[0] // 2)).save(Path(a.dirs.split(",")[0]) / f"{Path(img).stem}_comp.jpg", quality=85)

if __name__ == "__main__":
    main()
