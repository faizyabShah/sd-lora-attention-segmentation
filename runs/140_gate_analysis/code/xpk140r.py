"""Run 140b positive fits on the paper 2 reference photos (run 117 photos, same dumps as the current profiles; CPU).
Per word and gate module (8+up16 source modules 4-7):
  mo     check: mean of the top-5% most-attended queries per photo (= the current profile; max diff printed)
  mo10   mean of the top-10% queries (everything the dump stores)
  P2/P4  2 / 4 positive prototypes: centroids of the top-5% queries (jc_mneg.cluster, as the negatives)
-> xg140/posfit/m<mi>.pt; raw top-5% positives (head-split, fp16) per word -> raw_m<mi>.pt (round 6 retrieval)"""
import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def main():
    import torch
    import torch.nn.functional as F
    import jc_d118 as D18
    D, S92, S93 = D18.D, D18.S92, D18.S93
    import jc_mneg as M
    torch.manual_seed(140)
    pd = D.W92 / D.BB / f"t{D.T}" / "prof"; J = sorted(json.loads((S92.W90 / "jobs.json").read_text()), key=lambda x: int(x["img"]))
    fs = [pd / f"{x['img']}.npz" for x in J]; assert all(f.exists() for f in fs), "missing dumps"
    mods = [str(v) for v in np.load(fs[0])["modules"]]; out = Path("/home/shafa/sg_comp/tmp/cs/xg140/posfit"); out.mkdir(parents=True, exist_ok=True)
    f93 = S93.Fits(D.BB, {(D.T, "head", D.FIT)})[(D.T, "head", D.FIT)]
    pos = {mi: defaultdict(list) for mi in D.GATE_MI}; t0 = time.perf_counter()
    for j, f in enumerate(fs):
        z = np.load(f)
        for k in z.files:
            if k.startswith("p."):
                _, v, mi = k.split("."); mi = int(mi)
                if mi in pos:
                    pos[mi][v].append(z[k])
        if j % 500 == 0:
            print(f"  loaded {j}/{len(fs)} {time.perf_counter() - t0:.0f}s", flush=True)
    for mi in D.GATE_MI:
        m = mods[mi]; N = S92.side_of(m) ** 2; kp = max(1, round(0.05 * N)); H = 8; res = {"mo10": {}, "P2": {}, "P4": {}}; raw = {}; dm = []
        hf = lambda L: S93.heads_split(torch.from_numpy(np.concatenate(L).astype(np.float32)), H)          # as jc_d114.fit
        for v, L in sorted(pos[mi].items()):
            P5 = hf([x[:kp] for x in L]); mo = P5.mean(0)
            if (v, m) in f93["mo"]:
                dm.append(float((mo - f93["mo"][(v, m)].float().cpu()).abs().max()))
            res["mo10"][(v, m)] = hf(L).mean(0); raw[(v, m)] = P5.half()
            for K in (2, 4):
                res[f"P{K}"][(v, m)] = M.cluster(F.normalize(P5, dim=1).to(M.DEV), K)[0].cpu()
        torch.save(raw, out / f"raw_m{mi:02d}.pt")
        if not (out / f"m{mi:02d}.pt").exists():
            torch.save(res, out / f"m{mi:02d}.pt")
        print(f"module {mi} ({m}) {len(pos[mi])} words; mo vs current profile max {max(dm):.1e} over {len(dm)}; "
              f"P4 sizes {np.bincount([v.shape[0] for v in res['P4'].values()])}; {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
