"""Run 123b confirmation scoring (frozen rule, PLAN_123b.md). VOCSET=conf. Per-image I/U for bootstrap."""
import os, sys
import numpy as np
os.environ.setdefault("VOCSET", "conf")
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
import xs, voc_score as V


def perimg(labs):
    out = []
    for (iid, M, gt, ft), L in zip(xs.data, labs):
        v = gt != 255; I = np.zeros(21); U = np.zeros(21)
        for c in range(21):
            p = (L == c) & v; t = gt == c; I[c] = (p & t).sum(); U[c] = (p | t).sum()
        out.append((I, U))
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def miou(I, U):
    ok = U > 0; return 100 * np.mean(I[ok] / U[ok])


def main():
    arms = {}
    arms["iSeg released (TagCLIP)"] = [xs.isg("tag", iid)[0] for iid, *_ in xs.data]
    arms["ours + CLIP&joint check"] = [V.assign(M, xs.keepset("both", iid, M, gt, ft), "argmax", 0.55) for iid, M, gt, ft in xs.data]
    xs.FAMSRC = "tag"; arms["fused + TagCLIP"] = xs.fuse_run("itag", 0.3, "prod", 0.35)
    xs.FAMSRC = "set_super"; arms["FUSED + VOTE2 (frozen rule)"] = xs.fuse_run("vote2", 0.3, "prod", 0.35)
    arms["ceiling: ours, true list"] = [V.assign(M, xs.keepset("oracle", iid, M, gt, ft), "argmax", 0.55) for iid, M, gt, ft in xs.data]
    arms["ceiling: iSeg, true list"] = [xs.isg("given", iid)[0] for iid, *_ in xs.data]
    xs.FAMSRC = "given"; arms["ceiling: fused, true list"] = xs.fuse_run("oracle", 0.5, "prod", 0.3)
    P = {k: perimg(v) for k, v in arms.items()}
    m1 = V.task1(xs.data)[0]; print(f"{len(xs.data)} images | paper task (ours, class given): {m1:.1f} | iSeg Task 1 (from its label map): {xs.t1_from_labels(arms['iSeg released (TagCLIP)']):.1f}")
    for k, (I, U) in P.items():
        print(f"  {k:32s} multi-class mIoU {miou(I.sum(0), U.sum(0)):.1f}")
    rng = np.random.default_rng(0); n = len(xs.data)
    def diff(a, b):
        IA, UA = P[a]; IB, UB = P[b]; d0 = miou(IA.sum(0), UA.sum(0)) - miou(IB.sum(0), UB.sum(0)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(miou(IA[j].sum(0), UA[j].sum(0)) - miou(IB[j].sum(0), UB[j].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"  {a} − {b}: {d0:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print("PRIMARY:"); diff("FUSED + VOTE2 (frozen rule)", "iSeg released (TagCLIP)")
    print("secondary:"); diff("fused + TagCLIP", "iSeg released (TagCLIP)"); diff("FUSED + VOTE2 (frozen rule)", "ours + CLIP&joint check")

if __name__ == "__main__":
    main()
