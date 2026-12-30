# Run 122: Cityscapes-like generation + NEGATE auto-segmentation (TRDP exploration, overnight 2026-12-29/30)

This is exploratory. No ground truth exists for generated images, so a public Cityscapes-trained SegFormer-B5 (`nvidia/segformer-b5-finetuned-cityscapes-1024-1024`, supervised) serves as **pseudo ground truth**. All numbers below are agreement with SegFormer, not true accuracy.

Scratch work is in `/home/shafa/sg_comp/tmp/cs` (images, maps, logs). The code is copied to `code/` and small figures are in `fig/`.

## 1. Image generation: the existing LoRAs are fine at half strength

- **Full strength (scale 1.0), any rank or checkpoint:** the images are recognisably Cityscapes, but:
  - the ego-car bonnet with the Mercedes star appears in almost every image;
  - the colours are tinted green-grey;
  - objects are small, and people are smeared.
- **Frozen SD 1.5:** clean, but not dashcam-like (wrong viewpoint and framing).
- **The existing rank-8 or rank-64 LoRA at scale 0.5:** sharp, natural colours, dashcam viewpoint, and mostly no bonnet.
  - This is the "lighter LoRA" the owner asked about, with no retraining needed.
  - Scale 0.6–0.7 brings the bonnet back.
  - Checkpoint 400 at full strength is lighter in style but keeps the bonnet.
- **Prompts that name nearby objects give scenes with many classes.** Examples: "pedestrians crossing at a crosswalk, a cyclist, parked cars, a bus, traffic lights…". The negative prompt "blurry, distorted, deformed, low quality, cartoon" also helps.
- **Wide 1024×512 output is very Cityscapes-like,** but objects become tiny, and our segmentation runs on 512×512 squares. Square images are kept.

See `fig/final64_images.jpg`: 64 images from the final configuration, with no selection.

## 2. Auto-segmentation with NEGATE (paper 2 method, run 117 reference photos)

- **Class words:** 18 Cityscapes classes. Gate profiles already existed for 17 of them, from COCO train2017 captioned photos:
  - road, sidewalk, building, wall, fence, traffic light, sign (traffic sign), tree (vegetation), grass (terrain), sky, person (with rider), car, truck, bus, train, motorbike, bicycle.
- **"pole"** was added with the paper's recipe (20 caption-matched COCO photos, 480 negatives).
- **Development set:** 48 images (seeds 100–102). **Final set:** 64 images (seeds 200–203).
  - Words queried: the classes named in each image's prompt (label-free).
  - All choices (LoRA scale, prompts, merge rule) were made on the development set; the final set was scored once.

### Final set (64 images, rank 8 and rank 64 at scale 0.5, 8 prompts × 4 seeds)

**Per-class masks** (the paper's task: class word given, binary mask at 0.55). This is class-macro IoU against SegFormer over (image, class) items where SegFormer finds at least 1% area.

| | class-macro | road | building | tree | sky | car | person | bus | sidewalk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No gate | 28.0 | 32 | 48 | 27 | 3 | 46 | 8 | 65 | 7 |
| **NEGATE (gated)** | **44.4** | **64** | **61** | **78** | **52** | **59** | **50** | 65 | 7 |

**Merged label map** (one label per pixel; things-first merge of the prompt-named classes):

| Metric | NEGATE | No gate |
|---|---:|---:|
| Dataset mIoU vs SegFormer | 18.5 | 8.9 |
| Same, if told which classes are present (development set, upper bound only) | 27.4 | 12.5 |

The development set (all 18 words queried, so absent words included) gave the same picture: per class 41.7 vs 25.9; merged map with prompt-named words 18.7.

### What works and what doesn't

- **The gate is the difference everywhere.** It removes most false activations for classes that are present: tree, sky, road and person all go from unusable to reasonable.
- **Absent words still get a mask.** This is the main failure. The method assumes the queried class is present, because each map is normalised to its own peak.
  - Prompts are only loosely followed: of the classes named in a prompt, only 58% cover at least 1% of the image.
  - Small classes (traffic light, sign, pole, bicycle, truck, motorbike) are named but tiny or absent.
  - An absent object word lands on the most salient object: "bicycle" goes to the row of cars, "sky" to a cyclist.
- **Stuff classes compete badly.** Sidewalk vs road is never separated (about 5–9 IoU). Wall and fence fall onto the road.
- **Label-free presence tests tried, none good enough:**
  - gate retention (gated over ungated attention mass): AUC 0.71;
  - raw gated peak: AUC 0.61;
  - "named in the prompt": AUC 0.80 (development, all 18 words queried).
- **Other merge rules tried, none better than things-first:**
  - argmax over per-word maps;
  - raw-attention competition;
  - one joint prompt with all classes (with and without word-order averaging and per-word normalisation): 12–14 mIoU.
  - overlap de-duplication (drop a word whose mask overlaps 30–70% with stronger words' masks): 18.1–18.5 vs 18.7 on development, not adopted.

## 3. Verdict for TRDP

- **Presentable:**
  - Cityscapes-style images from SD 1.5 with a half-strength LoRA (clear, varied, many classes).
  - Label-free per-class masks for the large classes (road, building, vegetation, sky, car, bus, person) that clearly improve with the gate: +16 IoU class-macro against a supervised Cityscapes model.
  - A qualitative figure (`fig/final_panels_examples.jpg`: image | SegFormer | ours | no gate) shows the gate's effect at a glance.
- **Not presentable as is:**
  - Full 19-class Cityscapes label maps for training a driving model. Merged quality is about 18 mIoU against SegFormer, about 27 even with oracle class presence.
  - Small classes (pole, sign, traffic light) and sidewalk are not usable.
- **To get there:**
  - Class presence would need a label-free detector, or prompts the generator follows reliably.
  - Multi-class competition (stuff classes in particular) is a separate research problem that our binary method does not address.

## 4. Light LoRA on cropped frames (bonnet removed): the best generator

- **Training:** a new rank-8 LoRA (`/home/shafa/sg_comp/tmp/cs/lora_light`, 62 MB), trained in about 20 minutes on one V100.
  - Data: 1,000 Cityscapes train frames, keeping the top 80% of each frame (the ego-car bonnet removed), centre square at 512 px, with the existing Florence-2 captions.
  - Schedule: 1,500 steps (about 6 epochs vs about 20 for the original LoRAs), batch 2 × accumulation 2, lr 1e-4.
- **Images:** no bonnet or Mercedes star at any strength.
  - At scale 0.7 the images are sharp, keep the Cityscapes palette and framing, and show people and cyclists clearly.
  - See `fig/light_lora_vs_old.jpg`. Rows: old rank 8 at 0.5; new LoRA at 500 steps × 1.0; new final × 0.7; new final × 1.0.
- **Second final set:** 64 images, new LoRA at 0.7 and 1.0, same 8 prompts and seeds 200–203, segmented and scored exactly as in section 2.

| | Per-class class-macro | road | building | tree | sky | car | person | Merged mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No gate | 30.0 | 19 | 50 | 32 | 5 | 57 | 13 | 8.2 |
| **NEGATE** | **50.7** | **68** | **61** | **82** | **57** | **69** | **46** | **19.2** |

Prompt-named classes actually present in the image (≥1% area): 61%, against 58% with the old LoRA.

Figures:
- `fig/light_final64_images.jpg`: all 64 images.
- `fig/light_panels_examples.jpg`: image | SegFormer | ours | no gate, for the six prompts at seed 200 (not hand-picked).

## Recommendation

- **Generator:** the light cropped-frame LoRA at scale 0.7.
- **TRDP framing:** "label-free per-class masks for generated driving scenes". Show road, building, vegetation, sky, car and person masks, with the +20 IoU gain from the gate against a supervised Cityscapes model.
- **Don't** present the merged 19-class maps as training labels yet.
- **Next steps if wanted:**
  1. A label-free class-presence check, so absent prompt words don't get masks.
  2. A road-vs-sidewalk rule, or merging those two classes.
  3. Prompts with fewer, larger objects.

## 5. Run 122b: presence check for absent classes (plan in `PLAN_122b_presence.md`, fixed before scoring)

- **Rule:**
  - CLIP ViT-L/14 (image-text pretraining only) checks each queried word's gated mask in two views: a crop filled with the mean colour outside the mask, and patches inside the mask.
  - The word is kept if its probability among the 18 class names is ≥ 0.2.
  - Stuff masks are painted largest first, with thing masks on top.
- **Confirmation set:** 48 fresh light-LoRA images (seeds 300–305), all 18 words queried. Dataset mIoU vs SegFormer, image bootstrap. Full output in `result_122b.txt`.

| | all 18 words queried | prompt words queried |
|---|---:|---:|
| NEGATE, keep every word (before) | 12.3 | 20.2 |
| **NEGATE + presence check** | **24.1** | **26.3** |
| No gate + same presence check | 11.8 | 13.6 |

- **Primary passed:** check − before (all 18) = **+11.8 [+7.9, +14.7]**.
- **Secondary:**
  - prompt words: +6.1 [+2.6, +8.3];
  - gate vs no gate, both with the check: +12.4 (all 18), +12.7 (prompt words);
  - all-18 with the check vs the earlier report's setting (prompt words, keep all): +4.0 [+0.4, +6.7].
- **What changed** (`fig/presence_check_1.jpg`, `_2.jpg`: first image per prompt, not hand-picked):
  - false sign, traffic-light and sidewalk masks over buildings and the road are mostly gone;
  - building rises 12 → 65; tree, grass, car and bus improve.
- **New weakness:** the check sometimes drops road or sky, which are present in every image. Road falls from 61 (prompt words, keep all) to 30–40.
  - CLIP crops of large stuff regions are ambiguous.
  - This is the next thing to fix.
- **The method no longer needs the prompt's word list:** querying all 18 classes with the check beats the old prompt-word setting.

## 6. Why Cityscapes scores far below VOC/COCO (analysis, 2026-12-30)

- **Sets:**
  - 48 fresh generated images (`s_lconf`, light LoRA at 0.7);
  - 48 real Cityscapes train frames (`s_real`), same crop and same method, all 18 words queried.
- Pseudo-truth is SegFormer. It was trained on these real frames, so its truth there is cleaner than on the generated images.
- **Joint-gate exploration (stopped, dev only):**
  - Per-class profile competition as a presence check matched the CLIP check (22.5–24.6 vs 22.2–24.5).
  - Seed-level competition raised the oracle-presence ceiling on the 16 light-LoRA dev images (33.3 → 38.4), but not the result after the presence check by much (22.5 → 24.5–25.2).
  - sdev2 was not finished when stopped.

**Where the points go (generated / real):**

| Step | Generated | Real Cityscapes |
|---|---:|---:|
| Paper metric (class given and present ≥ 1%, binary, class-macro) | 39.6 | 49.5 |
| Same, VOC/COCO-type classes only | 52.6 | 63.1 |
| Merged label map, oracle presence | 33.5 | 43.8 |
| Merged, CLIP presence check | 24.1 | 29.5 |
| Merged, every queried class kept | 12.3 | 12.0 |
| 7 Cityscapes categories, merged, oracle / check / keep all | 58.8 / 51.3 / 36.9 | 58.1 / 47.9 / 32.9 |

Paper numbers in the same paper metric: VOC val 75.8, Context 51.1, COCO 53.8.

**Causes:**

1. **A different task.**
   - VOC/COCO numbers are class-word segmentation: the class is given, known to be present, and scored as its own mask.
   - In that metric, real Cityscapes is at the Context level (49.5 vs 51.1).
   - The 24–26 is a multi-class label map with absent classes queried. The paper never measures that task.
2. **Absent classes:** −10 to −14 points with the CLIP check, about −21 to −32 with no check (oracle vs check vs keep all). This is the largest single loss.
3. **Overlap between classes:** −6 points from the paper metric to the oracle merge.
4. **Small and thin objects:**
   - Street scenes have 6.6 classes per image vs 1.3 in VOC.
   - The median item is 6–8% of the image vs 13% in VOC; 39–42% of items are under 5% of the image (VOC 23%).
   - IoU falls with size: 75 above 20% of the image, 59 at 5–20%, 34 at 2–5%, 22 at 1–2%.
   - Poles, signs and traffic lights are instances of 0.3–0.5% of the image.
5. **Resolution:**
   - The 64×64 attention ceiling is 79.6 (pole 48).
   - The gate is computed at 8×8 and 16×16. The 16×16 ceiling is 51.6, with sign 13, traffic light 15, pole 7.
6. **Classes SD cannot separate even when given:** sidewalk 5–11, wall 4–10, pole 9–19.
7. **Generated vs real:**
   - Real frames score about 10 higher with oracle presence (43.8 vs 33.5) and in the paper metric (49.5 vs 39.6). The CLIP-check gap is smaller (29.5 vs 24.1), and keeping every class gives the same (12.0 vs 12.3).
   - Part of this is objects: generated buses and cars are smaller.
   - Part is cleaner pseudo-truth on real frames: SegFormer's mean confidence on small classes is 0.78–0.93 on generated images vs 0.91–0.98 on real.
