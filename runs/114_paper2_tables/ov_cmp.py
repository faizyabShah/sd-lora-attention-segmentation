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
K = ["n", "each", "R5", "ours", "R100", "none", "ctx", "all", "K1", "K2", "K8", "K16", "noF", "nohead"]
A = {k: np.stack([at(z[f"{k}|R2|g"]) for z in Z]) for k in K}
for nm, m in (("voc20", np.isin(cls, list(VOC20))), ("dev30", ~np.isin(cls, list(VOC20)) & ~np.isin(cls, list(H30))), ("held30", np.isin(cls, list(H30))), ("other60", ~np.isin(cls, list(VOC20)))):
    S = Set(cls[m], grp[m], 2000)
    print(nm, "  ".join(f"{k} {100*S.miou(A[k][m]):.1f} ({'{:+.1f} [{:+.1f},{:+.1f}]'.format(*(100*np.array(S.delta(A[k][m], A['n'][m]))))})" for k in K), flush=True)
