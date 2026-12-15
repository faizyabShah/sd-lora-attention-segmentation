# Run 93 smoke (job 270309, erdos V100, 2026-12-15)

Every step on a few items, separate work dir; run 92's stored profile queries read-only.

- dev93 smoke items: VOC 3 photos, COCO 3, Context 2, coco60d 4. The 30 / 30 split printed in the log.
- Gate code: `g_multi` with gain 4 equals `jc_realvoc37.g_mk4` (assert on the first item of each dev / eval job).
- Stages 1–6 ran on both backbones. Feature arms (head / cg / ci / hcg / hci), gains, the four walk graphs and two
  noise draws all give distinct maps; the column guard rejects arms that drop a column.
- Old-settings maps vs run 92's captures: same GPU type (erdos) 2.4e-4 – 1.9e-3 (one gated SD 1.5 item 6.3e-3); run 92
  items captured on renyi (A100) differ by up to 5e-2 (cross-GPU; old and new always share one capture in run 93).
- Report builds; the 20 / 30 / 30 COCO groups cover every COCO item (assert). Smoke numbers are meaningless.
- Timing per dev item (SD 2.1): 0.3–0.9 s; walk-graph stage 3.2 s. Mean-query pass 0.2 s per photo.
