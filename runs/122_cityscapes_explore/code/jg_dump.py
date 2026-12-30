"""Joint-gate dump: for every image and every queried word's pass, the consensus gate (method's 8+up16 source, 64x64) and the
positive-profile cosine (same modules, consensus) of ALL 18 classes, computed on that pass's query features.
-> <seg dir>/<stem>_jg.npz: G [P passes, 18 classes, 64, 64], S same, words (pass order = class order = CSW)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from seg import CSW, EXTRA


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seg", required=True); a = ap.parse_args(); d = Path(a.seg)
    import torch, torch.nn.functional as F
    import jc_d118 as D18
    D, S93 = D18.D, D18.S93; S92 = D.S92; S4 = D.S4
    import jc_realvoc as R, jc_ours44 as O44, jc_lab76 as L76, jc_mneg as M_
    from PIL import Image
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method()
    for w, f in EXTRA.items():
        z = torch.load(f, weights_only=False)
        fits.head["mo"].update({k: v.to(M_.DEV) for k, v in z["mo"].items()}); fits.head["neg"].update({k: {4: v[4].to(M_.DEV)} for k, v in z["neg"].items()})
    def kw(w):
        if w in EXTRA:
            return w, w
        return O44.keyword("context", w, Wm) if w in O44.NEW else O44.keyword("coco", w, Wm)
    words = list(CSW); KW = {w: kw(w) for w in words}
    src = Path(json.loads((d / "src.json").read_text())["images"])
    for f in sorted(x for x in d.glob("*_ours.npz") if not x.name.startswith("clip")):
        stem = f.name[:-len("_ours.npz")]; out = d / f"{stem}_jg.npz"
        if out.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(src / f"{stem}.png").convert("RGB"))
        G = np.zeros((len(words), len(words), 64, 64), np.float16); Sm = np.zeros_like(G)
        for p, w in enumerate(words):
            key, word = KW[w]
            with torch.no_grad():
                rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, D.T, S92.PX)
                order = list(rec.ca_order); low = [m for m in order if S92.side_of(m) < 64]
                U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
                Hh = {m: rec.q[m].shape[0] for m in low}; rec.clear()
                sel = S4.sel_modules(c["src"], low)
                hs = {m: S93.heads_split(U[m], Hh[m]) for m in sel}
                for k, wk in enumerate(words):
                    kk = KW[wk][0]; gl, sl = [], []
                    for m in sel:
                        mo = fits.head["mo"].get((kk, m)); C4 = fits.head["neg"].get((kk, m))
                        if mo is None or C4 is None:
                            continue
                        s = int(np.sqrt(hs[m].shape[0]))
                        g = S93.g_multi(hs[m], mo, C4[4], 4.0); cs = F.normalize(hs[m], dim=1) @ F.normalize(mo, dim=0)
                        gl.append(F.interpolate(g.float().view(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0])
                        sl.append(F.interpolate(cs.float().view(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0])
                    if gl:
                        G[p, k] = (sum(gl) / len(gl)).clamp(0, 1).cpu().numpy(); Sm[p, k] = (sum(sl) / len(sl)).cpu().numpy()
        np.savez_compressed(out, G=G, S=Sm, words=np.array(words))
        print(stem, f"{time.perf_counter() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
