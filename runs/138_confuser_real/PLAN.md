# Run 138: confuser negatives on the real sets, frozen before any capture

**System:** run 131's system (true primary class list, gate + iSeg walk + background class), with 4 noise draws.
- **Two gates in the same pass:** the current gate, and the current gate plus run 135's confuser negatives (cn2, first 2 confuser centroids appended).
- **Why 4 draws:** half the cost; run 130 showed the plateau by 4–8.

**Sets:** the run 131 primary items of VOC val (1,409), COCO (4,571) and Context (5,104). iSeg given = the run 131 iSeg maps.

**PRIMARY per set:** Δ mIoU (cn2 K4 bgc − current K4 bgc), paired-image bootstrap (2,000).
- **Overall pass:** VOC lower bound > 0 AND at least one of COCO / Context lower bound > 0.
- **Non-inferiority on the remaining set:** lower bound > −1.0.

**SECONDARY:** cn2 K4 bgc − iSeg given, per set (do we pass iSeg).

**Descriptive:** current K4 − iSeg; isg decoder; Task 1; K1.

## Amendment 2026-12-30 (owner, before any scoring): K = 8

For consistency with run 131, all K4 quantities above become K8: PRIMARY = cn2 K8 bgc − current K8 bgc; SECONDARY = cn2 K8 bgc − iSeg given. The K4 capture was stopped after a few VOC images, deleted, and never scored. Jobs run on any GPU.
