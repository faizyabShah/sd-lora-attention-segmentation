"""Gate profile for a new word with the paper's recipe (run 117 rules): 20 COCO train2017 photos with the word in >= 2 of 5
captions (positives, prompt = the word), 480 of the run 117 reference photos with no caption matching (negatives, their own
prompt, read with the word's keys); head features, top 5 % / 1 %, F filter, 4 centroids, gate modules only."""
import argparse, json, re, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--word", required=True); ap.add_argument("--forms", required=True)
    ap.add_argument("--exclude", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch, torch.nn.functional as F
    from PIL import Image
    import jc_d118 as D18
    D, S92, S93 = D18.D, D18.S92, D18.S93
    import jc_lab76 as L76, jc_trio as Tr, jc_ov42 as O, jc_mneg as M, jc_realvoc as R
    from jc_ours44 import SYN44
    import jc_ours44 as O44
    pat = re.compile(r"\b(" + "|".join(a.forms.split(",")) + r")(s|es)?\b"); exc = [e for e in a.exclude.split(",") if e]
    def match(c):
        c = c.lower()
        for e in exc:
            c = c.replace(e, " ")
        return pat.search(c) is not None
    caps = defaultdict(list)
    for x in json.loads((O.COCO / "annotations/captions_train2017.json").read_text())["annotations"]:
        caps[x["image_id"]].append(x["caption"])
    J = json.loads((Path("/home/shafa/sg_comp/jc_ref117") / "jobs.json").read_text()); used = {x["img"] for x in J}
    pos = sorted(i for i, c in caps.items() if sum(match(t) for t in c) >= 2 and i not in used)
    rng = np.random.default_rng(42); pos = [pos[k] for k in rng.permutation(len(pos))[:20]]
    negc = [x for x in J if not any(match(t) for t in caps[x["img"]])]
    neg = [negc[k] for k in np.random.default_rng(4200).permutation(len(negc))[:480]]
    print(f"{a.word}: {len(pos)} positives, {len(neg)} negatives (of {len(negc)} clean reference photos)", flush=True)
    pipe, rec = S93.backbone(D.BB); Wm = R.word_map(); low = None
    P = defaultdict(list); N = defaultdict(list); t0 = time.perf_counter()
    jobs = [("p", i, f"train2017/{i:012d}.jpg", a.word) for i in pos]
    for x in neg:
        w = x["own"]; pw = w if w in SYN44 else O.pword(w, Wm); jobs.append(("n", x["img"], x["path"], pw))
    with torch.no_grad():
        for kind, i, path, pw in jobs:
            rec.pair = set(); L76.one_pass(D.BB, pipe, rec, np.asarray(Image.open(O.COCO / path).convert("RGB")), f"A photograph of a {pw}", pw, D.T, S92.PX)
            if low is None:
                low = [m for m in rec.ca_order if S92.side_of(m) < 64]; K = Tr.class_keys({"pipe": pipe, "ca_modules": low}, [a.word])
            for mi in D.GATE_MI:
                m = low[mi]; q = F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1); n = q.shape[0]
                k = max(1, round((0.05 if kind == "p" else 0.01) * n)); idx = O.word_attn(rec, K, a.word, m).topk(k).indices
                (P if kind == "p" else N)[m].append(q[idx].float())
            rec.clear()
    print(f"passes {len(jobs)} in {time.perf_counter() - t0:.0f}s", flush=True)
    res = {"mo": {}, "neg": {}}; torch.manual_seed(121)
    for m in P:
        Pf = S93.heads_split(torch.cat(P[m]), 8); mo = Pf.mean(0); mon = F.normalize(mo, dim=0)
        X = F.normalize(S93.heads_split(torch.cat(N[m]), 8), dim=1); tau = float((F.normalize(Pf, dim=1) @ mon).median()); kk = (X @ mon) < tau
        X = X[kk] if int(kk.sum()) > 0 else X
        res["mo"][(a.word, m)] = mo.cpu(); res["neg"][(a.word, m)] = {4: M.cluster(X, 4)[0].cpu()}
        print(f"  {m}: kept {int(kk.sum())}/{len(kk)} negatives", flush=True)
    torch.save(res, a.out); print("saved", a.out)

if __name__ == "__main__":
    main()
