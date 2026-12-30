"""Joint-prompt closed-vocabulary labelling: one t100 pass with all class words in one prompt; per-word cross-attention
column (softmax over the prompt's tokens), optionally x our per-word gate (consensus, as NEGATE), averaged over the seed
modules; label = argmax over words of the seed, or of a linear walk of the seeds (+ guided filter). Scored vs SegFormer."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from seg import CSW, PAL, EXTRA

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True); ap.add_argument("--sf", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--listed", action="store_true")
    ap.add_argument("--panels", type=int, default=12); ap.add_argument("--orders", type=int, default=1)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import torch, torch.nn.functional as F
    from PIL import Image
    import jc_d118 as D18
    D, S92, S93, S4 = D18.D, D18.S92, D18.S93, D18.D.S4
    import jc_lab76 as L76, jc_realvoc as R, jc_ours44 as O44, jc_mneg as M
    from jc_d166 import guided
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method()
    for w, f in EXTRA.items():
        z = torch.load(f, weights_only=False); fits.head["mo"].update({k: v.to(M.DEV) for k, v in z["mo"].items()})
        fits.head["neg"].update({k: {4: v[4].to(M.DEV)} for k, v in z["neg"].items()})
    def kw(w):
        if w in EXTRA: return w, w
        return O44.keyword("context", w, Wm) if w in O44.NEW else O44.keyword("coco", w, Wm)
    WJ = json.loads((Path(a.images) / "words.json").read_text()); names = list(WJ)[: a.limit or None]
    words_all = list(CSW); widx = {w: i for i, w in enumerate(words_all)}
    tok = pipe.tokenizer; I = {}; P = {}
    ARMS = ("n", "g", "nm", "gm", "nz", "gz")
    for arm in ARMS:
        for rd in ("seed", "walk", "walkg"):
            I[(arm, rd)] = np.zeros((2, len(words_all)))
    for ni, nm in enumerate(names):
        t0 = time.perf_counter(); img = np.asarray(Image.open(Path(a.images) / nm).convert("RGB")); H, W = img.shape[:2]
        words = [w for w in words_all if (not a.listed or w in WJ[nm] or w in ("road", "building", "sky", "tree"))]
        A = {}; PQ = U = Hh = None; rng = np.random.default_rng(ni)
        for o_ in range(a.orders):
          perm = list(range(len(words))) if o_ == 0 and a.orders == 1 else list(rng.permutation(len(words)))
          pw = [kw(words[j])[1] for j in perm]; prompt = ", ".join(pw)
          ids = tok(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(pipe.device)
          pos = []; cur = 1
          for p_ in pw:
              n_ = len(tok(p_, add_special_tokens=False)["input_ids"]); pos.append(list(range(cur, cur + n_))); cur += n_ + 1   # ", " is one token
          assert cur - 1 <= 76, prompt
          with torch.no_grad():
            emb = pipe.text_encoder(ids)[0]
            rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, prompt, pw[0], D.T, S92.PX)
            order = list(rec.ca_order); side = {m: S92.side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
            ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
            if U is None:
                U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}; Hh = {m: rec.q[m].shape[0] for m in low}
                PQ = [rec.pair_qk[m] for m in S93.L_UP3]
            inv = np.argsort(perm)
            for m in ms:
                mod = pipe.unet.get_submodule(m); e = mod.norm_encoder_hidden_states(emb) if getattr(mod, "norm_cross", None) else emb
                k = mod.to_k(e.to(mod.to_k.weight.dtype)).reshape(1, 77, mod.heads, -1).permute(0, 2, 1, 3)[0].float()
                pr = (rec.q[m].float() @ k.transpose(-1, -2) * rec.scale[m]).softmax(-1).mean(0)       # [N, 77]
                Am = torch.stack([pr[:, pos[inv[j]]].sum(-1) for j in range(len(words))])               # [nw, N] in `words` order
                A[m] = A.get(m, 0) + Am / a.orders
            rec.clear()
        with torch.no_grad():
            seeds = {}
            for arm in ("n", "g"):
                v = 0
                for m in ms:
                    a_ = A[m].clone()
                    if arm == "g":
                        for j, w in enumerate(words):
                            g = D.gates(fits, "ours", kw(w)[0], low, U, Hh); s_ = [mm for mm in sel if mm in g]
                            if s_:
                                Gm = L76.consensus(g, s_, {mm: side[mm] for mm in ms}, 64)
                                if m in Gm: a_[j] = a_[j] * Gm[m].clamp(0, 1) ** float(c["gamma"])
                    v = v + F.interpolate(a_.reshape(1, -1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0]
                v = (v / len(ms)).reshape(len(words), -1)
                seeds[arm] = v
                mn, mx = v.min(1, keepdim=True)[0], v.max(1, keepdim=True)[0]; seeds[arm + "m"] = (v - mn) / (mx - mn).clamp(min=1e-12)
                seeds[arm + "z"] = v / v.mean(1, keepdim=True).clamp(min=1e-12)
            Gr = S92.graph(PQ, float(c["tau"]))
            res = {}
            for arm in ARMS:
                S = seeds[arm]; Wk = S92.walk(Gr, S, float(c["alpha"]))
                up = lambda X: F.interpolate(X.reshape(1, -1, 64, 64).float(), size=(H, W), mode="bilinear", align_corners=False)[0].cpu().numpy()
                res[(arm, "seed")] = up(S); res[(arm, "walk")] = up(Wk)
                res[(arm, "walkg")] = np.stack([guided(x, img) for x in res[(arm, "walk")]])
            del Gr; torch.cuda.empty_cache()
        lab = np.load(Path(a.sf) / f"{Path(nm).stem}_sf.npz")["lab"]
        t = np.full(lab.shape, 255, np.int16)
        for w, ids_ in CSW.items():
            t[np.isin(lab, ids_)] = widx[w]
        for key_, X in res.items():
            pm = np.array([widx[w] for w in words])[X.argmax(0)]
            for k_ in range(len(words_all)):
                p_, t_ = pm == k_, t == k_
                I[key_][0, k_] += (p_ & t_ & (t != 255)).sum(); I[key_][1, k_] += ((p_ & (t != 255)) | t_).sum()
            if ni < a.panels and key_[1] == "walkg":
                P.setdefault(nm, {})[key_[0]] = pm
        if ni < a.panels:
            Pt = PAL.copy(); ct = np.zeros_like(img); ct[t != 255] = Pt[[CSW[words_all[i]][0] for i in t[t != 255]]]
            cols = [img, ct] + [PAL[[CSW[words_all[i]][0] for i in range(len(words_all))]][P[nm][arm]] for arm in ("g", "n", "gz")]
            row = np.concatenate(cols, 1); Image.fromarray(row.astype(np.uint8)).resize((row.shape[1] // 2, row.shape[0] // 2)).save(out / f"{Path(nm).stem}_joint.jpg", quality=85)
        print(f"{nm} {len(words)} words {time.perf_counter() - t0:.1f}s", flush=True)
    for key_, X in I.items():
        ok = X[1] > 0; pc = {words_all[k]: X[0, k] / X[1, k] for k in range(len(words_all)) if ok[k]}
        print(f"{key_[0]} {key_[1]:5s} mIoU {100 * np.mean(list(pc.values())):.1f} | " + " ".join(f"{w}:{100 * v:.0f}" for w, v in pc.items()), flush=True)

if __name__ == "__main__":
    main()
