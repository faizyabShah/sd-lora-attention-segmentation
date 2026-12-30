"""iSeg as released (run 44 wrapper's transcription of test_step) on the 100 VOC train images; also saves the soft map `fam`
(after bilinear to photo size) so its parts can be combined with ours. Modes: tag (TagCLIP labels, primary), given (GT list).
Run in env `iseg` with BRACE_CACHE_DIR=/home/shafa/sg_comp/tmp/cs/ic."""
import os, sys, time, json
from pathlib import Path
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
import jc_iseg44 as J


def seg(mode, shard, nsh):
    import numpy as np, torch, cv2, imageio
    import torch.nn.functional as F
    from functools import reduce
    from operator import add
    A, cfg = J.config("voc"); sys.path.append(str(J.REPO / "base"))
    from wsss.iSeg import iSeg
    from util.cam import cam_to_label
    model = iSeg(cfg).cuda().eval(); model.on_test_start(); names = model.class_name
    from jc_names44 import method_index
    out = J.WORK / "iseg" / f"voc_{mode}"; out.mkdir(parents=True, exist_ok=True)
    (out / "names.json").write_text(json.dumps({"names": names, "bg_thr": cfg.cam_bg_thr}))
    for name, (path, qcls) in J.photos("voc")[shard::nsh]:
        o = out / f"{name}.npz"
        if o.exists():
            continue
        t0 = time.time(); img = np.asarray(imageio.imread(path)); H, W = img.shape[:2]
        x = cv2.resize(img[..., :3].astype(np.float32) / 255.0, dsize=(cfg.test_mask_size, cfg.test_mask_size))
        image = torch.from_numpy(x.transpose(2, 0, 1))[None].cuda().half()
        if mode == "given":
            ids = sorted(method_index("iseg", "voc", names, c) for c in qcls)
        elif mode.startswith("set_"):
            ids = json.loads((Path(os.environ["BRACE_CACHE_DIR"]) / "sets" / f"{mode[4:]}.json").read_text())[name]
            if not ids:
                np.savez_compressed(o, label=np.zeros((H, W), np.uint8), cls_ids=np.array([], int), fam=np.zeros((20, H, W), np.float16)); continue
        else:
            ids = sorted(int(i) for i in np.atleast_1d(np.load(Path(cfg.classified_result_dir) / f"{name}.npy")))
        model.cls_label = torch.tensor(ids, device="cuda", dtype=torch.int64)
        model.token_start_ids = []; model.token_sel_ids = []
        img_label = [model.class_name[i] for i in model.cls_label]; text = "a photograph of "; last_cls = None
        for idx, cls in enumerate(img_label):
            text += cls + " and "
            model.token_start_ids.append(model.token_start_ids[idx - 1] + 1 + model.all_tokens[last_cls][0] if idx > 0 else 4)
            model.token_sel_ids.append([model.token_start_ids[-1] + sel_id for sel_id in model.all_tokens[cls][1]]); last_cls = cls
        text = text[:-5] + " and other object and background" + model.bg_context
        with torch.no_grad():
            model.test_t_embedding = model.get_text_embedding(text); meaning_index = reduce(add, model.token_sel_ids)
            model.test_t_embedding[:, meaning_index] *= cfg.enhanced if cfg.no_use_cross_enh else 1
            split_mask, fam = model.get_masks(image, cfg.test_mask_size)
            fam = F.interpolate(fam[None], size=(H, W), mode="bilinear", align_corners=False)[0]
            cls_label = F.one_hot(model.cls_label, model.num_parts).sum(0)
            _, pred = cam_to_label(fam[None], cls_label=cls_label[None], bkg_thre=cfg.cam_bg_thr)
        model.stable_diffusion.feature_maps = {}; model.stable_diffusion.toq_maps = {}; model.stable_diffusion.attention_maps = {}
        np.savez_compressed(o, label=pred[0].cpu().numpy().astype(np.uint8), cls_ids=np.array(ids), fam=fam.cpu().numpy().astype(np.float16))
        print(mode, name, [names[i] for i in ids], f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "labels":
        class A_: set = "voc"; limit = 0; shard = 0; num_shards = 1
        J.labels(A_())
    else:
        seg(cmd, int(sys.argv[2]), int(sys.argv[3]))
