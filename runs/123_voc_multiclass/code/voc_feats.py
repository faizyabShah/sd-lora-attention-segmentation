"""Presence features for voc100 (gated maps): CLIP ViT-L/14 logits over the 20 VOC names for the mean-fill crop and in-mask
patches of each class mask (>= 0.55), and the joint-profile cosine of all 20 classes on each class's own pass (8+up16 consensus).
-> <dir>/<id>_feat.npz: clip_fill [20, 20], clip_patch [20, 20] (nan if empty), S [20 passes, 20 classes, 64, 64]."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from clipfeat import TEMPL, fill_crop, patches
VOC = ROOT / "datasets/voc2012/VOCdevkit/VOC2012"


def main(d, arm="ours"):
    d = Path(d); import torch, torch.nn.functional as F
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    import jc_d118 as D18
    D, S93 = D18.D, D18.S93; S92 = D.S92; S4 = D.S4
    import jc_lab76 as L76
    cls = json.loads((d / "classes.json").read_text()); C20, KW = cls["classes"], cls["keys"]
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); c = D.method()
    M = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").cuda().eval(); P = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    with torch.no_grad():
        T = []
        for w in C20:
            t = P(text=[tp.format(w) for tp in TEMPL], return_tensors="pt", padding=True).to("cuda")
            e = M.get_text_features(**t); e = e / e.norm(dim=-1, keepdim=True); e = e.mean(0); T.append(e / e.norm())
        T = torch.stack(T)
    def enc(ims):
        with torch.no_grad():
            x = P(images=[Image.fromarray(i) for i in ims], return_tensors="pt").to("cuda"); e = M.get_image_features(**x)
            return (100 * (e / e.norm(dim=-1, keepdim=True)) @ T.T).cpu().numpy()
    for f in sorted(d.glob(f"*_{arm}.npz")):
        iid = f.name[:-len(f"_{arm}.npz")]; o = d / f"{iid}_feat.npz"
        if o.exists():
            continue
        img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB")); Mp = np.load(f)["maps"].astype(np.float32)
        cf = np.full((20, 20), np.nan, np.float32); cp = np.full((20, 20), np.nan, np.float32)
        for k in range(20):
            m = Mp[k] >= 0.55
            if m.sum() < 16:
                continue
            cf[k] = enc([fill_crop(img, m)])[0]; pt = patches(img, m)
            if pt:
                cp[k] = enc(pt).mean(0)
        S = np.zeros((20, 20, 64, 64), np.float16)
        for p, cname in enumerate(C20):
            key, word = KW[cname]
            with torch.no_grad():
                rec.pair = set(S93.L_UP3); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, D.T, S92.PX)
                order = list(rec.ca_order); low = [m_ for m_ in order if S92.side_of(m_) < 64]
                U = {m_: F.normalize(rec.q[m_].permute(1, 0, 2).reshape(rec.q[m_].shape[1], -1), dim=-1) for m_ in low}
                Hh = {m_: rec.q[m_].shape[0] for m_ in low}; rec.clear(); sel = S4.sel_modules(c["src"], low)
                hs = {m_: F.normalize(S93.heads_split(U[m_], Hh[m_]), dim=1) for m_ in sel}
                for k, ck in enumerate(C20):
                    sl = []
                    for m_ in sel:
                        mo = fits.head["mo"].get((KW[ck][0], m_))
                        if mo is None:
                            continue
                        s = int(np.sqrt(hs[m_].shape[0])); cs = hs[m_] @ F.normalize(mo, dim=0)
                        sl.append(F.interpolate(cs.float().view(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0])
                    if sl:
                        S[p, k] = (sum(sl) / len(sl)).cpu().numpy()
        np.savez_compressed(o, clip_fill=cf, clip_patch=cp, S=S)
        print(iid, flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
