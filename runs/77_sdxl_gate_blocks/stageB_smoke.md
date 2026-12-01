# Run 77 stage B: SDXL gate block set on dev76 (`PLAN.md`)

Seed: all 60 low-level blocks, t 100, 1024 px, graph first. Class-macro mIoU at 0.55, no filter; score = mean of VOC and COCO. Rule C: highest score; within 0.010 of it, the earliest arm in F6, T5, T10, T20, A60, P60.

3 items. Run 76's SDXL arm is F6.

| arm | gate blocks | seed VOC / COCO | R2 VOC | R2 COCO | score |
|---|---:|---|---:|---:|---:|
| none | 0 | 0.733 / nan | 0.954 | nan | nan |
| F6 | 6 | 0.243 / nan | 0.316 | nan | nan |
| T5 | 5 | 0.471 / nan | 0.631 | nan | nan |
| T10 | 10 | 0.453 / nan | 0.631 | nan | nan |
| T20 | 20 | 0.459 / nan | 0.626 | nan | nan |
| A60 | 60 | 0.333 / nan | 0.316 | nan | nan |
| P60 | 60 | 0.254 / nan | 0.313 | nan | nan |

**Chosen (rule C): F6** (score nan; none nan).

Block ranking (dev76 stage A single-block seed score, t100, 1024): `up_blocks.0.a0.b1` 0.320, `up_blocks.0.a0.b0` 0.283, `up_blocks.0.a0.b2` 0.267, `up_blocks.0.a1.b1` 0.256, `mid_block.a0.b4` 0.253, `down_blocks.2.a1.b0` 0.249, `down_blocks.2.a1.b4` 0.247, `down_blocks.2.a1.b8` 0.246, `up_blocks.0.a0.b3` 0.241, `mid_block.a0.b3` 0.240, `mid_block.a0.b8` 0.236, `down_blocks.2.a1.b7` 0.232, `down_blocks.2.a1.b2` 0.230, `up_blocks.0.a0.b4` 0.226, `down_blocks.2.a1.b3` 0.220, `down_blocks.2.a1.b9` 0.218, `up_blocks.0.a0.b5` 0.215, `down_blocks.2.a1.b1` 0.215, `up_blocks.0.a1.b3` 0.210, `up_blocks.0.a1.b0` 0.209
