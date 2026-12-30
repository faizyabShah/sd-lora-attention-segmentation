"""Run 134: spill negatives for the gate (label-free, same reference photos as run 118).
On each word's own positive reference photos, rows ranked 5-10% by the word's attention (just below the top-5% positives)
that are less similar to the positive mean than the median positive (run 90's F rule) = where attention spills off the object.
Clustered into K centroids per (word, module), head feature space. Gate modules only (8 + up16).
-> /home/shafa/sg_comp/tmp/cs/spill/spill.pt  {K: {(word, module): [K, D]}}"""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")


QQ = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5


def main():
    import torch
    import torch.nn.functional as F
    import jc_d118 as D18
    import jc_mneg as M
    S93 = D18.S93
    REF = Path("/home/shafa/sg_comp/jc_ref117/sd15/t100"); pd = REF / "prof"; pm = REF / "pmean"
    import json
    J = sorted(json.loads((Path("/home/shafa/sg_comp/jc_ref117") / "jobs.json").read_text()), key=lambda x: int(x["img"]))
    mods = [str(v) for v in np.load(pd / f"{J[0]['img']}.npz")["modules"]]
    gate_mods = [i for i, m in enumerate(mods) if m.startswith("mid_block") or m.startswith("up_blocks.1.")]
    fits = D18.D.Fits114(); dev = M.DEV
    out = {2: {}, 4: {}}; stat = defaultdict(list)
    for mi in gate_mods:
        m = mods[mi]; N = S93.S92.side_of(m) ** 2; a, b = max(1, round(0.05 * N)), max(2, round(0.10 * N))
        rows = defaultdict(list)
        for x in J:
            z = np.load(pd / f"{x['img']}.npz"); H = int(np.load(pm / f"{x['img']}.npz")[f"H.{mi:02d}"])
            for k in z.files:
                if k.startswith("p.") and k.endswith(f".{mi:02d}"):
                    rows[k.split(".")[1]].append((torch.from_numpy(z[k][:a].astype(np.float32)), torch.from_numpy(z[k][a:b].astype(np.float32)), H))
        for v, L in rows.items():
            mo = fits.head["mo"].get((v, m))
            if mo is None:
                continue
            H = L[0][2]; mon = F.normalize(mo.to(dev), dim=0)
            Xp = F.normalize(S93.heads_split(torch.cat([t[0] for t in L]).to(dev), H), dim=1)
            X = S93.heads_split(torch.cat([t[1] for t in L]).to(dev), H)
            tau = float(torch.quantile(Xp @ mon, QQ))                                    # run 90's F threshold: median positive similarity
            sim = F.normalize(X, dim=1) @ mon
            keep = sim < tau; Xs = F.normalize(X[keep], dim=1)
            stat[m].append(int(keep.sum()))
            for K in (2, 4):
                if Xs.shape[0] >= K:
                    C, _, _ = M.cluster(Xs, K); out[K][(v, m)] = C.cpu()
        print(m, "words", len(rows), "median spill rows", int(np.median(stat[m])) if stat[m] else 0, flush=True)
    Path("/home/shafa/sg_comp/tmp/cs/spill").mkdir(exist_ok=True); torch.save(out, f"/home/shafa/sg_comp/tmp/cs/spill/spill_q{QQ}.pt")


if __name__ == "__main__":
    main()
