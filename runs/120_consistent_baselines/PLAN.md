# Run 120: one method list across the paper's tables

Written and committed before any result of this run is scored.

## Why

The real-photo table re-runs ten methods, but the generated table re-runs only NERVE and SCLIP, and on run 43's
images rather than the images our NEGATE row uses. The plug-in table gates DiffSegmenter, iSeg and NERVE but not the
other two diffusion-attention baselines of the real-photo table (DAAM, OVAM). This run fills both gaps with the
current method (run 118 / run 119 artefacts). Nothing here changes the method.

## A. Generated benchmarks: re-run baselines on NEGATE's images

- **Images and truth:** run 118's generated captures (`jc_d118/cap_gen_{voc,coco}`: the 490 VOC-Sim and 707 COCO-Cap
  images the paper's NEGATE row is computed on, with OVAM's masks). Every re-run row is therefore paired with NEGATE.
- **Methods:** DiffSegmenter, iSeg (with its own tagger), SCLIP, ClearCLIP, NACLIP, ProxyCLIP, OVDiff, all as released,
  through run 44's drivers unchanged (`jc_diffseg44`, `jc_iseg44`, `jc_clip44`, OVDiff's README steps as in run 44);
  NERVE through run 43's driver (`jc_nerve43`, VOC21 config, SD 2.1-base), as for the current generated row.
- **Setting:** each generated set is presented to the drivers as a PASCAL VOC column (the 20 VOC classes; each driver's
  VOC configuration and vocabulary), exactly as on PASCAL VOC val. Query word = the class name, as on VOC val.
- **OVDiff:** its VOC prototypes were deleted in an earlier cleanup and are rebuilt with the README steps (support set
  of 32 images per class, seed 43, as run 44); prediction as run 44.
- **Read-outs:** as on real photos (run 44): each method's own label map / binarisation; DiffSegmenter min-max > 0.5.
- **Reported:** class-macro mIoU on VOC-Sim, COCO-Cap and COCO-Cap split by word in / not in the prompt; NEGATE − method
  with 95% paired image-bootstrap intervals (2,000).
- **Paper rule (fixed now):** the generated table lists every training-free method of the real-photo table with these
  numbers. NERVE and SCLIP rows are replaced by their re-runs on NEGATE's images (paired), whatever the values.
  Published rows (DAAM, Attn2Mask, OVAM, Grounded Diffusion, DatasetDM, OVAM + token) stay quoted, as now.

## B. Plug-in table: gate on DAAM and OVAM

- **Maps:** run 44's stored maps (`jc_real44/daam`, `jc_real44/ovam`: 64 × 64, the same maps as the real-photo table).
- **Gate:** run 119's gates (`jc_gate119/gate`, the paper's gate built from the corrected reference photos), 64 × 64.
- **Arms (same map, same items):** ungated = the map; gated = map × gate. Then each method's own read-out (run 44):
  DAAM bilinear, min-max, > 0.4; OVAM bilinear, / max, × self-attention rescaled to [0.85, 1], > 0.4.
- **Reported:** ungated → gated and the gain with 95% paired photo-bootstrap intervals on PASCAL VOC, PASCAL Context and
  COCO-Object. **Paper rule (fixed now):** both rows enter the plug-in table whatever the sign of the gain.
- Check: the ungated arms reproduce run 44's DAAM and OVAM rows (41.7 / 23.4 / 35.3 and 46.0 / 26.0 / 30.9).

## No promotion

This is reporting, not method selection: no arm of ours changes. Nothing on COCO-Cap or the real sets is tuned.

## Jobs

`scripts/jc_r120.py` (prep, run, score-gen, score-plug, report), `submit.sh`. Logs in `/home/shafa/sg_comp/tmp/r120`.
