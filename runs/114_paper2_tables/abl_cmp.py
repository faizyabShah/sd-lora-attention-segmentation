import os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
import jc_score44 as S44, jc_sd93 as S93
from jc_ladder70 import Set
T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
D = Path(os.environ.get("D114_WORK", "/home/shafa/sg_comp/jc_d114"))
VOC20 = {"aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair","cow","dining table","dog","horse","motorbike","person","potted plant","sheep","sofa","train","tv"}
H30 = set(S93.split30()[1])
fs = sorted(f for f in (D / "scores_real_coco").glob("*.npz") if ".tmp" not in f.name); Z = [np.load(f) for f in fs]
cls = np.array([str(z["cls"]) for z in Z]); grp = np.array([str(z["img"]) for z in Z])
K = ["n|seed|raw", "n|R2|raw", "each|R2|raw", "ours|R2|raw", "ours|R2|g", "ours|R2|crf", "noF|R2|g", "nohead|R2|g", "ours|V0|raw", "ours|D1|raw", "ours|V0|g",
     "none|R2|g", "ctx|R2|g", "K1|R2|g", "K2|R2|g", "K8|R2|g", "K16|R2|g", "each|R2|g", "all|R2|g", "n|R2|g"]
for nm, m in (("voc20", np.isin(cls, list(VOC20))), ("dev30", ~np.isin(cls, list(VOC20)) & ~np.isin(cls, list(H30))), ("held30", np.isin(cls, list(H30)))):
    S = Set(cls[m], grp[m], 10)
    print(nm, " | ".join(f"{k} {100*S.miou(np.stack([at(z[k]) for z in Z])[m]):.1f}" for k in K), flush=True)
