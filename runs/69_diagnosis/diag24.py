"""Run 69 diag 24 (exploratory, real dev): what the seed lands on when it lands on the wrong object.
Per item, at 64 x 64: gated seed s (paper 2), ungated word cross-attention raw, end-of-text token attention eos,
final R2g map, and each annotated object's mask (other items of the same photo). Dumped for photo-level analysis."""
import sys, os; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore")
import torch, torch.nn.functional as F
from lib65 import items, reseed, mmt, up64
OUT = "/home/shafa/sg_comp/tmp/r69"


def m64(t):
    return F.adaptive_avg_pool2d(torch.from_numpy(t.astype("float32"))[None, None], (64, 64)).reshape(-1)


def main(shard, nshard):
    res = {}
    with torch.no_grad():
        for n, o in enumerate(items("real", shard, nshard)):
            e = o.tg[-1] + 1; assert int(o.ids[e]) == 49407, (o.id, o.ids[e])
            raw = mmt(sum(up64(o.CA[m].float()[:, o.tg].mean(-1)) for m in o.CA))
            eos = mmt(sum(up64(o.CA[m].float()[:, e]) for m in o.CA))
            sot = mmt(sum(up64(o.CA[m].float()[:, 0]) for m in o.CA))
            res[o.id] = {"s": o.s.cpu(), "raw": raw.cpu(), "eos": eos.cpu(), "sot": sot.cpu(), "g": o.g.cpu(),
                         "R": reseed(o.G, o.s).cpu(), "t": m64(o.t), "valid": m64(o.valid), "other": m64(o.other)}
            if n % 50 == 0: print("diag24", shard, n, flush=True)
    torch.save(res, f"{OUT}/diag24_{shard}.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
