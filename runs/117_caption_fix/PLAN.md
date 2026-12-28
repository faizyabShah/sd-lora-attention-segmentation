# Run 117: corrected caption rules for the reference photos — SD 1.5 development screen

**Why.** An audit (2026-12-28, COCO labels used only to measure) found that the caption rule picking a word's reference
photos was corrupted for many words: "dog" matched "hot dog" (7 of dog's 20 photos), "toaster" matched "toaster oven"
(14/20 without a toaster), "bowl" matched "toilet bowl", "car" matched "train car", "bike" matched motorbikes, a single
caption mentioning "orange" (often the colour) or "table" was enough. Mean positive purity over the 80 COCO words: 0.869.

**Fix (`scripts/jc_ref117.py jobs`; owner go-ahead 2026-12-28).** A photo is a positive of a word only if at least 2 of its
5 captions mention it (was 1), with compound names excluded for the shorter word (FIX in the script). Absence is unchanged
(no caption mentions the word), with the corrected rules. Same procedure, sizes and seeds as runs 42 / 44 / 90 otherwise
(20 positives per word, 480 negatives, exclusive assignment, smaller pools first). Development and screening photos
(dev92/93/94, dev76, lab116c) are excluded from the reference pool. New jobs: 2260 photos (82 shared with the old set);
positive purity 0.951 (old 0.869); negatives containing the word 1.24%.

**Profiles.** SD 1.5 profile pass at t 100 (run 92 code), mean-query pass (run 93), fit head features p5q1F (run 93 code)
→ `jc_ref117/sd15/t100/fit/`. Everything else is the adopted method (run 94 SD 1.5 arm).

## Development screen (registered before any score)

Items: dev94 (1460) + lab116c (3090), development photos only (VOC train, Context train, COCO train VOC classes and the 30
dev classes; no held-out class, no evaluation image). One capture per item; both arms from the same pass:
- **old**: adopted profiles (run 93 fits); **new**: run 117 profiles.

Score: class-macro mIoU at 0.55, guided filter, per group (VOC, Context, COCO VOC cl., COCO 30 dev cl.), pooled over both
item sets. **Primary:** mean of the four group differences new − old, 95% image bootstrap (1000) lower bound > 0, and no
group below −0.5. Passing → a registered full SD 1.5 run on all benchmarks, then SD 2.1 and SDXL with their own profile
passes. Failing → reported as is; the corrected rule may still be adopted on grounds of correctness (owner's call).
Descriptive: per-word differences for the words whose positives changed most in purity.
