# Table 3: NEGATE (run 114, = run 94 SD 1.5) vs baselines (run 44 scores), paired photo bootstrap 2000 (descriptive)
import os, sys, glob, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
import jc_score44 as S44, jc_sd93 as S93
from jc_ladder70 import Set
T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
D = Path(os.environ.get("D114_WORK", "/home/shafa/sg_comp/jc_d114"))
VOC20 = {"aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair","cow","dining table","dog","horse","motorbike","person","potted plant","sheep","sofa","train","tv"}
H30 = set(S93.split30()[1])
for s in ("voc", "context", "coco"):
    B = S44.load(s); idx = {k: i for i, k in enumerate(B["id"])}
    fs = sorted(f for f in (D / f"scores_real_{s}").glob("*.npz") if ".tmp" not in f.name)
    Z = [np.load(f) for f in fs]; ids = [f.stem for f in fs]; bi = np.array([idx[i] for i in ids])
    cls = np.array([str(z["cls"]) for z in Z]); grp = np.array([str(z["img"]) for z in Z])
    ours = {k: np.stack([at(z[k]) for z in Z]) for k in ("ours|R2|g", "ours|R2|crf", "ours|V0|raw", "n|R2|g")}
    base = {k: np.stack([at(v) for v in B[k][bi]]) for k in ("nerve|own", "iseg|own", "diffseg|0.5") if k in B}
    subsets = [("all", np.ones(len(ids), bool))]
    if s == "coco":
        subsets += [("voc20", np.isin(cls, list(VOC20))), ("dev30", ~np.isin(cls, list(VOC20)) & ~np.isin(cls, list(H30))), ("held30", np.isin(cls, list(H30)))]
    if s == "context":
        subsets += [("held30", np.isin(cls, list(H30)))]
    for nm, m in subsets:
        S = Set(cls[m], grp[m], 2000)
        f = lambda x: 100 * S.miou(x[m])
        dl = lambda x, y: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * np.array(S.delta(x[m], y[m]))))
        print(f"{s:8s} {nm:7s} n={m.sum():5d} ours {f(ours['ours|R2|g']):.1f} nerve {f(base['nerve|own']):.1f} iseg {f(base['iseg|own']):.1f} nogate {f(ours['n|R2|g']):.1f}"
              f" | ours-nerve {dl(ours['ours|R2|g'], base['nerve|own'])} | ours-2steps {dl(ours['ours|R2|g'], ours['ours|V0|raw'])} | ours-crf {dl(ours['ours|R2|g'], ours['ours|R2|crf'])}", flush=True)
