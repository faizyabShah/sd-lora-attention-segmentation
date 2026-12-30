"""Run 136 (owner idea): EM-style refit of the gate's positive profile and negative centroids (label-free, same photos).
Per (word, gate module), head features, rows from run 117's stored dumps:
  fixed positives  : top P0 of each positive photo (most attended; >= 1 row)
  candidates       : the rest of each positive photo's stored top-10% band (top PB)
  fixed negatives  : top 1% of the word's attention on the 480 absent-object photos (as now; F filter not applied: the EM decides)
  init             : mo = mean(fixed positives); C = the current 4 negative centroids
  repeat 10 x      : candidates -> argmax cosine over [mo, C1..C4]; fixed negatives -> nearest C_j;
                     mo = mean(fixed pos + candidates assigned to mo); C_j = normalised mean of its rows
-> em/em_<P0>_<PB>.pt {(word, module): {"mo": [D], "C": [4, D]}}"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
P0, PB = float(sys.argv[1]), float(sys.argv[2])


def main():
    import torch
    import torch.nn.functional as F
    import jc_d118 as D18, jc_mneg as M
    from jc_real44 import VOC20
    import jc_realvoc as R, jc_ours44 as O44
    S93 = D18.S93; fits = D18.D.Fits114(); dev = M.DEV; Wm = R.word_map()
    WORDS = {O44.keyword("voc", c, Wm)[0] for c in VOC20}
    REF = Path("/home/shafa/sg_comp/jc_ref117/sd15/t100"); J = json.loads(Path("/home/shafa/sg_comp/jc_ref117/jobs.json").read_text())
    mods = [str(v) for v in np.load(REF / "prof" / f"{J[0]['img']}.npz")["modules"]]
    gidx = [i for i, m in enumerate(mods) if m.startswith("mid_block") or m.startswith("up_blocks.1.")]
    out = {}
    for mi in gidx:
        m = mods[mi]; N = S93.S92.side_of(m) ** 2; k0, kb, kn = max(1, round(P0 * N)), max(2, round(PB * N)), max(1, round(0.01 * N))
        pos = defaultdict(list); neg = defaultdict(list); H = None
        for x in J:
            z = np.load(REF / "prof" / f"{x['img']}.npz"); H = H or int(np.load(REF / "pmean" / f"{x['img']}.npz")[f"H.{mi:02d}"])
            for k in z.files:
                if not k.endswith(f".{mi:02d}"):
                    continue
                kind, v, _ = k.split(".")
                if v not in WORDS:
                    continue
                if kind == "p":
                    pos[v].append(z[k][:kb].astype(np.float32))
                else:
                    neg[v].append(z[k][:kn].astype(np.float32))
        for v in sorted(WORDS):
            C0 = fits.head["neg"].get((v, m))
            if C0 is None or v not in pos:
                continue
            hs = lambda a: S93.heads_split(torch.from_numpy(np.concatenate(a)).to(dev), H)
            Pfix = hs([a[:k0] for a in pos[v]]); Cand = hs([a[k0:] for a in pos[v]]); Nfix = hs(neg[v])
            mo = Pfix.mean(0); C = C0[4].to(dev).float().clone()
            nC, nN = F.normalize(Cand, dim=1), F.normalize(Nfix, dim=1)
            for it in range(10):
                A = torch.cat([F.normalize(mo, dim=0)[None], F.normalize(C, dim=1)])
                ac = (nC @ A.T).argmax(1); an = (nN @ F.normalize(C, dim=1).T).argmax(1)
                mo = torch.cat([Pfix, Cand[ac == 0]]).mean(0)
                for j in range(C.shape[0]):
                    rows = torch.cat([nC[ac == j + 1], nN[an == j]])
                    if rows.shape[0]:
                        C[j] = F.normalize(rows.mean(0), dim=0)
            out[(v, m)] = {"mo": mo.cpu(), "C": C.cpu(), "frac_pos": float((ac == 0).float().mean())}
        print(m, "e.g. chair kept-as-positive fraction of candidates:", round(out.get(("chair", m), {}).get("frac_pos", -1), 2), flush=True)
    Path("/home/shafa/sg_comp/tmp/cs/em").mkdir(exist_ok=True); torch.save(out, f"/home/shafa/sg_comp/tmp/cs/em/em_{P0}_{PB}.pt")


if __name__ == "__main__":
    main()
