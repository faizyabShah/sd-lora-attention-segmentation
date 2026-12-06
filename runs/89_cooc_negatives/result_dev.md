# Run 89, stage 1: development (`PLAN.md`)

COCO train2017 development photos, 20 VOC classes, 1716 items; class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap (2000).

## 1. mIoU and Δ vs the method (L)

| Arm | mIoU | Δ vs L [95%] |
|---|---:|---|
| u- | 0.513 | -0.077 [-0.094, -0.061] |
| L (method) | 0.590 | — |
| P1 | 0.590 | +0.000 [-0.003, +0.004] |
| P3 | 0.596 | +0.006 [+0.002, +0.012] |
| A1 | 0.586 | -0.004 [-0.008, +0.001] |
| A3 | 0.582 | -0.008 [-0.014, -0.002] |

## 2. Selection (pre-registered)

- Selected candidate: **P3**, Δ +0.006 [+0.002, +0.012].
- Rule: Δ ≥ +0.010 and lower bound > 0 → **FAIL: run 89 stops at development**.

## 3. Same, R2 raw (descriptive)

| Arm | mIoU | Δ vs L [95%] |
|---|---:|---|
| u- | 0.510 | -0.077 [-0.094, -0.061] |
| P1 | 0.588 | +0.000 [-0.003, +0.004] |
| P3 | 0.594 | +0.007 [+0.002, +0.012] |
| A1 | 0.584 | -0.004 [-0.008, +0.001] |
| A3 | 0.580 | -0.008 [-0.014, -0.003] |

## 4. Co-occurring words (count of the 20 reference photos; photos behind the in-context centroid)

| Class | Words |
|---|---|
| aeroplane | person (6; 6), suitcase (3; 3) |
| apple | orange (8; 8), dining table (7; 7), person (5; 5) |
| backpack | person (12; 12), suitcase (6; 6), skis (4; 4) |
| banana | person (7; 7), dining table (6; 6) |
| baseball bat | person (20; 20), sports ball (13; 13) |
| baseball glove | person (18; 18), sports ball (9; 9), baseball bat (4; 4) |
| bear | teddy bear (6; 6), person (3; 3) |
| bed | person (6; 6), cat (4; 4), dog (4; 4) |
| bench | person (11; 11) |
| bicycle | person (13; 13), motorbike (11; 11), car (5; 5) |
| bird | — |
| boat | person (6; 6) |
| book | person (9; 9), bed (8; 8), dining table (5; 5) |
| bottle | dining table (9; 9), person (9; 9), sink (3; 3) |
| bowl | dining table (7; 7), banana (4; 4), orange (4; 4) |
| broccoli | carrot (7; 7), dining table (7; 7), bowl (5; 5) |
| bus | person (10; 10), car (3; 3) |
| cake | dining table (13; 13), person (10; 10), knife (3; 3) |
| car | person (5; 5), train (5; 5) |
| carrot | bowl (7; 7), dining table (6; 6), broccoli (4; 4) |
| cat | bed (7; 7), orange (3; 3), person (3; 3) |
| cell phone | person (16; 16), dining table (4; 4) |
| chair | person (6; 6), bed (5; 5), dining table (4; 4) |
| clock | person (5; 5) |
| cow | person (7; 7), dog (3; 3) |
| cup | dining table (15; 15), bowl (5; 5), person (5; 5) |
| dining table | bowl (4; 4), carrot (4; 4), laptop (3; 3) |
| dog | person (10; 10), dining table (3; 3) |
| donut | person (7; 7), cup (4; 4), dining table (4; 4) |
| elephant | person (11; 11) |
| fire hydrant | person (6; 6) |
| fork | dining table (9; 9), cake (5; 5), knife (5; 5) |
| frisbee | person (16; 16), dog (5; 5) |
| giraffe | — |
| hair drier | person (14; 14), sink (4; 4) |
| handbag | person (13; 13), cell phone (4; 4), dining table (4; 4) |
| horse | person (14; 14), cow (3; 3) |
| hot dog | person (12; 12), sandwich (6; 6), dining table (4; 4) |
| keyboard | tv (11; 11), mouse (8; 8), dining table (7; 7) |
| kite | person (18; 18) |
| knife | person (8; 8), pizza (7; 7), dining table (6; 6) |
| laptop | person (11; 11), dining table (8; 8), cat (5; 5) |
| microwave | oven (16; 16), dining table (4; 4), refrigerator (4; 4) |
| motorbike | person (14; 14), bicycle (7; 7), car (6; 6) |
| mouse | laptop (12; 12), keyboard (11; 11), tv (10; 10) |
| orange | dining table (7; 7), person (7; 7), apple (3; 3) |
| oven | sink (6; 6), microwave (5; 5), person (4; 4) |
| parking meter | car (6; 6), person (5; 5) |
| person | — |
| pizza | dining table (12; 12), person (10; 10), oven (3; 3) |
| potted plant | vase (4; 4), dining table (3; 3) |
| refrigerator | dining table (4; 4), oven (4; 4), person (4; 4) |
| remote | person (14; 14), chair (5; 5), tv (4; 4) |
| sandwich | dining table (9; 9), person (6; 6), bowl (4; 4) |
| scissors | person (9; 9), dining table (6; 6) |
| sheep | person (7; 7) |
| sink | toilet (9; 9), oven (5; 5), microwave (3; 3) |
| skateboard | person (20; 20) |
| skis | person (20; 20) |
| snowboard | person (20; 20), skis (7; 7) |
| sofa | person (7; 7), dining table (6; 6), cat (5; 5) |
| spoon | dining table (11; 11), bowl (8; 8), cake (8; 8) |
| sports ball | person (18; 18), tennis racket (7; 7), baseball bat (6; 6) |
| stop sign | traffic light (4; 4), person (3; 3) |
| suitcase | person (11; 11), aeroplane (3; 3), backpack (3; 3) |
| surfboard | person (19; 19) |
| teddy bear | bed (4; 4), dining table (4; 4), person (4; 4) |
| tennis racket | person (20; 20), sports ball (14; 14) |
| tie | person (19; 19) |
| toaster | oven (13; 13), microwave (8; 8), dining table (5; 5) |
| toilet | sink (10; 10), bowl (4; 4) |
| toothbrush | person (13; 13), cup (4; 4), sink (4; 4) |
| traffic light | car (5; 5), person (4; 4) |
| train | car (5; 5), person (5; 5), clock (3; 3) |
| truck | car (5; 5), person (4; 4) |
| tv | laptop (6; 6), person (6; 6), dining table (4; 4) |
| umbrella | person (15; 15), chair (4; 4) |
| vase | dining table (14; 14), chair (4; 4) |
| wine glass | dining table (13; 13), person (10; 10) |
| zebra | — |
