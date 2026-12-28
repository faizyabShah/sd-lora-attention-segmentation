# Run 118: full SD 1.5 run with the corrected reference photos (run 117)

Follows the passed run 117 development screen (+0.68 [+0.16, +1.24]); owner go-ahead 2026-12-28 ("Start full run").

**What.** Run 114's full pipeline (all paper 2 SD 1.5 tables: main results, components, gate design, reference photos,
OVAM token) re-run with the run 117 reference photos (`scripts/jc_d118.py`, wrapping `jc_d114.py` with the reference
paths pointed at `jc_ref117`). All fits are rebuilt on the new photos: head p5q1F (run 117), head p5q1N and raw p5q1F
(noF / nohead rows), context negatives, K 1–16, 5 / 100-photo profiles. 100-photo row: ranks 0–19 = the 20 references,
ranks 20–99 = further photos with ≥ 2 caption mentions, exclusive across words; some words have fewer than 100 such photos
(smallest 33), the row uses what exists. Benchmarks: VOC-Sim, COCO-Cap, VOC val, Context val, COCO val (all 80 classes;
other-60 subset reported). An `old` arm (the method with the current paper's profiles) is computed in the same capture.
Identity checks: `n|seed` and `old|seed` must reproduce run 94's capture (< 0.05).

**Registered primary (before any score).** Method at 0.55 with guided filter, `ours|R2|g` (new photos) − `old|R2|g`
(old photos), class-macro mIoU, photo/image bootstrap (2000) per benchmark. PASS if the mean of the five benchmark
differences has a 95% lower bound > 0 and no benchmark is below −0.5. Reported regardless; adoption (replacing run 114's
numbers in paper 2) is the owner's call. Secondary, descriptive: COCO other 60, every table row on the new photos.

If passed and adopted: SD 2.1 and SDXL get their own profile passes on the new photos and their backbone rows are redone;
the run 115 plug-in table is redone with the new fits.
