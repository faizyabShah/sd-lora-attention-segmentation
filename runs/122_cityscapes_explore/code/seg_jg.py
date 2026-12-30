"""Seed-level joint gate: for word k, each gate module's gate g_k is multiplied by k's softmax share (temperature T) of the
positive-profile cosine among all 18 classes at that location, computed on k's own pass, before the seed and the walk.
Writes <out>/<stem>_ours.npz (maps, words) like seg.py; rows.json / _sf / _jg linked from the base seg dir."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from seg import CSW, EXTRA


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=float, default=0.02); ap.add_argument("--beta", type=float, default=1.0); a = ap.parse_args()
    base, out = Path(a.base), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import torch, torch.nn.functional as F
    import jc_d118 as D18
    D, S93 = D18.D, D18.S93
    import jc_realvoc as R, jc_ours44 as O44, jc_score44 as S44, jc_mneg as M_
    from jc_d166 import guided
    from PIL import Image
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); st = S44.st
    for w, f in EXTRA.items():
        z = torch.load(f, weights_only=False)
        fits.head["mo"].update({k: v.to(M_.DEV) for k, v in z["mo"].items()}); fits.head["neg"].update({k: {4: v[4].to(M_.DEV)} for k, v in z["neg"].items()})
    def kw(w):
        if w in EXTRA:
            return w, w
        return O44.keyword("context", w, Wm) if w in O44.NEW else O44.keyword("coco", w, Wm)
    words = list(CSW); KW = {w: kw(w) for w in words}; KEYS = [KW[w][0] for w in words]
    _gates = D.gates
    def jgates(fits_, arm, key, low, U, H):
        g = _gates(fits_, arm, key, low, U, H)
        for m in list(g):
            h = S93.heads_split(U[m], H[m]); hn = F.normalize(h, dim=1); cs, mine = [], None
            for kk in KEYS:
                mo = fits_.head["mo"].get((kk, m))
                if mo is None:
                    continue
                if kk == key:
                    mine = len(cs)
                cs.append(hn @ F.normalize(mo, dim=0))
            if mine is None:
                continue
            sh = torch.softmax(torch.stack(cs) / a.T, 0)[mine]
            g[m] = g[m] * sh.clamp(min=0) ** a.beta
        return g
    D.gates = jgates
    src = Path(json.loads((base / "src.json").read_text())["images"]); (out / "src.json").write_text(json.dumps({"images": str(src)}))
    for n in ("rows.json", "clip.npz"):
        if (base / n).exists() and not (out / n).exists():
            os.symlink(base.resolve() / n, out / n)
    for f in sorted(x for x in base.glob("*_ours.npz") if not x.name.startswith("clip")):
        stem = f.name[:-len("_ours.npz")]
        for suf in ("_sf.npz", "_jg.npz"):
            if (base / f"{stem}{suf}").exists() and not (out / f"{stem}{suf}").exists():
                os.symlink(base.resolve() / f"{stem}{suf}", out / f"{stem}{suf}")
        if (out / f.name).exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(src / f"{stem}.png").convert("RGB")); H_, W_ = img.shape[:2]
        ws = [str(w) for w in np.load(f)["words"]]; maps = []
        for w in ws:
            key, word = KW[w]; res = D.compute(pipe, rec, fits, img, key, word, ("ours",))
            v = st.up(st.mm(res["ours"]["R2"].float().cpu().numpy().reshape(64, 64)), (H_, W_)); maps.append(guided(v, img))
        np.savez_compressed(out / f.name, maps=np.stack(maps).astype(np.float16), words=np.array(ws))
        print(stem, f"{time.perf_counter() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
