# Run 89, stage 1: development (`PLAN.md`)

COCO train2017 development photos, 20 VOC classes, 4 items; class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap (50).

## 1. mIoU and Δ vs the method (L)

| Arm | mIoU | Δ vs L [95%] |
|---|---:|---|
| u- | 0.530 | -0.200 [-0.377, +0.169] |
| L (method) | 0.730 | — |
| P1 | 0.728 | -0.002 [-0.007, +0.001] |
| P3 | 0.743 | +0.013 [-0.063, +0.178] |
| A1 | 0.700 | -0.030 [-0.093, +0.001] |
| A3 | 0.677 | -0.053 [-0.096, +0.015] |

## 2. Selection (pre-registered)

- Selected candidate: **P3**, Δ +0.013 [-0.063, +0.178].
- Rule: Δ ≥ +0.010 and lower bound > 0 → **FAIL: run 89 stops at development**.

## 3. Same, R2 raw (descriptive)

| Arm | mIoU | Δ vs L [95%] |
|---|---:|---|
| u- | 0.522 | -0.206 [-0.371, +0.132] |
| P1 | 0.728 | -0.000 [-0.004, +0.001] |
| P3 | 0.729 | +0.001 [-0.063, +0.139] |
| A1 | 0.706 | -0.022 [-0.068, +0.002] |
| A3 | 0.673 | -0.055 [-0.092, +0.012] |

## 4. Co-occurring words (count of the 20 reference photos; photos behind the in-context centroid)

| Class | Words |
|---|---|
| aeroplane | person (6; 0), suitcase (3; 0) |
| apple | orange (8; 0), dining table (7; 0), person (5; 0) |
| backpack | person (12; 0), suitcase (6; 0), skis (4; 0) |
| banana | person (7; 0), dining table (6; 0) |
| baseball bat | person (20; 0), sports ball (13; 0) |
| baseball glove | person (18; 0), sports ball (9; 0), baseball bat (4; 0) |
| bear | teddy bear (6; 0), person (3; 0) |
| bed | person (6; 0), cat (4; 0), dog (4; 0) |
| bench | person (11; 0) |
| bicycle | person (13; 13), motorbike (11; 11), car (5; 5) |
| bird | — |
| boat | person (6; 0) |
| book | person (9; 0), bed (8; 0), dining table (5; 0) |
| bottle | dining table (9; 0), person (9; 0), sink (3; 0) |
| bowl | dining table (7; 0), banana (4; 0), orange (4; 0) |
| broccoli | carrot (7; 0), dining table (7; 0), bowl (5; 0) |
| bus | person (10; 0), car (3; 0) |
| cake | dining table (13; 0), person (10; 0), knife (3; 0) |
| car | person (5; 0), train (5; 0) |
| carrot | bowl (7; 0), dining table (6; 0), broccoli (4; 0) |
| cat | bed (7; 0), orange (3; 0), person (3; 0) |
| cell phone | person (16; 0), dining table (4; 0) |
| chair | person (6; 0), bed (5; 0), dining table (4; 0) |
| clock | person (5; 0) |
| cow | person (7; 0), dog (3; 0) |
| cup | dining table (15; 0), bowl (5; 0), person (5; 0) |
| dining table | bowl (4; 0), carrot (4; 0), laptop (3; 0) |
| dog | person (10; 0), dining table (3; 0) |
| donut | person (7; 0), cup (4; 0), dining table (4; 0) |
| elephant | person (11; 0) |
| fire hydrant | person (6; 0) |
| fork | dining table (9; 0), cake (5; 0), knife (5; 0) |
| frisbee | person (16; 0), dog (5; 0) |
| giraffe | — |
| hair drier | person (14; 0), sink (4; 0) |
| handbag | person (13; 0), cell phone (4; 0), dining table (4; 0) |
| horse | person (14; 0), cow (3; 0) |
| hot dog | person (12; 0), sandwich (6; 0), dining table (4; 0) |
| keyboard | tv (11; 0), mouse (8; 0), dining table (7; 0) |
| kite | person (18; 0) |
| knife | person (8; 0), pizza (7; 0), dining table (6; 0) |
| laptop | person (11; 0), dining table (8; 0), cat (5; 0) |
| microwave | oven (16; 0), dining table (4; 0), refrigerator (4; 0) |
| motorbike | person (14; 14), bicycle (7; 7), car (6; 6) |
| mouse | laptop (12; 0), keyboard (11; 0), tv (10; 0) |
| orange | dining table (7; 0), person (7; 0), apple (3; 0) |
| oven | sink (6; 0), microwave (5; 0), person (4; 0) |
| parking meter | car (6; 0), person (5; 0) |
| person | — |
| pizza | dining table (12; 0), person (10; 0), oven (3; 0) |
| potted plant | vase (4; 0), dining table (3; 0) |
| refrigerator | dining table (4; 0), oven (4; 0), person (4; 0) |
| remote | person (14; 0), chair (5; 0), tv (4; 0) |
| sandwich | dining table (9; 0), person (6; 0), bowl (4; 0) |
| scissors | person (9; 0), dining table (6; 0) |
| sheep | person (7; 0) |
| sink | toilet (9; 0), oven (5; 0), microwave (3; 0) |
| skateboard | person (20; 0) |
| skis | person (20; 0) |
| snowboard | person (20; 0), skis (7; 0) |
| sofa | person (7; 0), dining table (6; 0), cat (5; 0) |
| spoon | dining table (11; 0), bowl (8; 0), cake (8; 0) |
| sports ball | person (18; 0), tennis racket (7; 0), baseball bat (6; 0) |
| stop sign | traffic light (4; 0), person (3; 0) |
| suitcase | person (11; 0), aeroplane (3; 0), backpack (3; 0) |
| surfboard | person (19; 0) |
| teddy bear | bed (4; 0), dining table (4; 0), person (4; 0) |
| tennis racket | person (20; 0), sports ball (14; 0) |
| tie | person (19; 0) |
| toaster | oven (13; 0), microwave (8; 0), dining table (5; 0) |
| toilet | sink (10; 0), bowl (4; 0) |
| toothbrush | person (13; 0), cup (4; 0), sink (4; 0) |
| traffic light | car (5; 0), person (4; 0) |
| train | car (5; 0), person (5; 0), clock (3; 0) |
| truck | car (5; 0), person (4; 0) |
| tv | laptop (6; 0), person (6; 0), dining table (4; 0) |
| umbrella | person (15; 0), chair (4; 0) |
| vase | dining table (14; 0), chair (4; 0) |
| wine glass | dining table (13; 0), person (10; 0) |
| zebra | — |
