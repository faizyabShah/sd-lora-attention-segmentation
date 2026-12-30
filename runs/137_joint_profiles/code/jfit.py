"""Run 137 (owner idea): profiles of all classes learned together.
Per gate module, one multinomial logistic classifier on head features (run 117 reference dumps, label-free):
  class w (one per word): top-5% rows of w's positive reference photos
  class "none":           top-1% false-activation rows of every word on its absent photos
Vocabularies: voc (the 20 VOC words + none) and all (all 113 profile words + none). Balanced class weights,
weight decay 1e-3, full-batch Adam 400 steps, temperature (logit scale) learned.
Gate for word w at a pixel = softmax probability of w.  -> jf/joint_<vocab>.pt {module: {"W","b","words"}}"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")


def main():
    import torch
    import torch.nn.functional as F
    import jc_d118 as D18, jc_mneg as M
    from jc_real44 import VOC20
    import jc_realvoc as R, jc_ours44 as O44
    S93 = D18.S93; dev = M.DEV; Wm = R.word_map()
    VOCW = sorted({O44.keyword("voc", c, Wm)[0] for c in VOC20})
    REF = Path("/home/shafa/sg_comp/jc_ref117/sd15/t100"); J = json.loads(Path("/home/shafa/sg_comp/jc_ref117/jobs.json").read_text())
    mods = [str(v) for v in np.load(REF / "prof" / f"{J[0]['img']}.npz")["modules"]]
    gidx = [i for i, m in enumerate(mods) if m.startswith("mid_block") or m.startswith("up_blocks.1.")]
    out = {"voc": {}, "all": {}}
    for mi in gidx:
        m = mods[mi]; N = S93.S92.side_of(m) ** 2; kp, kn = max(1, round(0.05 * N)), max(1, round(0.01 * N))
        pos = defaultdict(list); neg = []
        for x in J:
            z = np.load(REF / "prof" / f"{x['img']}.npz"); H = int(np.load(REF / "pmean" / f"{x['img']}.npz")[f"H.{mi:02d}"])
            for k in z.files:
                if not k.endswith(f".{mi:02d}"):
                    continue
                kind, v, _ = k.split(".")
                if kind == "p":
                    pos[v].append(z[k][:kp].astype(np.float32))
                elif kind == "n":
                    neg.append(z[k][:kn].astype(np.float32))
        hs = lambda a: S93.heads_split(torch.from_numpy(np.concatenate(a)).to(dev), H) * np.sqrt(H)   # per-head unit, concat
        Xn = hs(neg)
        for voc, words in (("voc", VOCW), ("all", sorted(pos))):
            Xs = [hs(pos[w]) for w in words] + [Xn]; y = torch.cat([torch.full((x.shape[0],), i, device=dev) for i, x in enumerate(Xs)])
            X = torch.cat(Xs); C = len(Xs); cw = (len(y) / (C * torch.bincount(y, minlength=C).float()))
            Wt = torch.zeros(C, X.shape[1], device=dev, requires_grad=True); b = torch.zeros(C, device=dev, requires_grad=True)
            opt = torch.optim.Adam([Wt, b], lr=0.05)
            for it in range(400):
                opt.zero_grad(); loss = F.cross_entropy(X @ Wt.T + b, y, weight=cw) + 1e-3 * (Wt ** 2).sum(); loss.backward(); opt.step()
            with torch.no_grad():
                acc = ((X @ Wt.T + b).argmax(1) == y).float(); pa = torch.stack([acc[y == i].mean() for i in range(C)])
            out[voc][m] = {"W": Wt.detach().cpu(), "b": b.detach().cpu(), "words": list(words) + ["__none__"], "H": H}
            ci = words.index("chair") if "chair" in words else None
            print(m, voc, C, "rows", X.shape[0], f"loss {loss.item():.3f} balanced acc {pa.mean():.2f}", f"chair acc {pa[ci]:.2f}" if ci is not None else "", flush=True)
    Path("/home/shafa/sg_comp/tmp/cs/jf").mkdir(exist_ok=True)
    for voc in out:
        torch.save(out[voc], f"/home/shafa/sg_comp/tmp/cs/jf/joint_{voc}.pt")


if __name__ == "__main__":
    main()
