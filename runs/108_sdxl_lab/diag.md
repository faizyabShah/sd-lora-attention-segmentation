# Run 108 diagnosis: where SDXL (run 107) loses to SD 1.5 (run 94)

Descriptive, from the saved run 107 / run 94 eval scores (`scripts/jc_xl108_diag.py`). Per row: class-macro mIoU at 0.55, at the best single threshold, with a per-item oracle threshold, and false-positive / false-negative shares at 0.55. Size rows: mean per-item IoU by true-object area.

```
thr grid [0.3, 0.325, 0.35, 0.375, 0.4, 0.425, 0.45, 0.475, 0.5, 0.525, 0.55, 0.575, 0.6, 0.625, 0.65, 0.675, 0.7]

=== voc n=1947
new-n|seed|raw   | 15: @.55 0.338 glob 0.561 oracle/item 0.650 fp% 0.05 fn% 0.66 | xl: @.55 0.463 glob 0.535 oracle/item 0.619 fp% 0.15 fn% 0.40
new-n|R2|raw     | 15: @.55 0.648 glob 0.650 oracle/item 0.728 fp% 0.21 fn% 0.20 | xl: @.55 0.630 glob 0.630 oracle/item 0.684 fp% 0.25 fn% 0.15
new-n|R2|g       | 15: @.55 0.649 glob 0.651 oracle/item 0.731 fp% 0.21 fn% 0.21 | xl: @.55 0.628 glob 0.628 oracle/item 0.681 fp% 0.25 fn% 0.15
new-g|seed|raw   | 15: @.55 0.437 glob 0.658 oracle/item 0.732 fp% 0.03 fn% 0.56 | xl: @.55 0.462 glob 0.608 oracle/item 0.674 fp% 0.06 fn% 0.47
new-g|R2|g       | 15: @.55 0.753 glob 0.753 oracle/item 0.807 fp% 0.11 fn% 0.12 | xl: @.55 0.692 glob 0.695 oracle/item 0.752 fp% 0.15 fn% 0.14
new-n|R2|g size: [0.00,0.02) n=146 15 0.388 xl 0.341 d -0.047; [0.02,0.10) n=649 15 0.564 xl 0.536 d -0.028; [0.10,0.30) n=721 15 0.701 xl 0.714 d +0.014; [0.30,1.01) n=431 15 0.654 xl 0.729 d +0.075
new-g|R2|g size: [0.00,0.02) n=146 15 0.564 xl 0.439 d -0.125; [0.02,0.10) n=649 15 0.703 xl 0.649 d -0.054; [0.10,0.30) n=721 15 0.831 xl 0.815 d -0.015; [0.30,1.01) n=431 15 0.835 xl 0.795 d -0.040
worst classes: bottle -0.24, potted plant -0.18, chair -0.14, train -0.13, sofa -0.10, motorbike -0.09, bus -0.06, dining table -0.05, horse -0.05, bicycle -0.03, boat -0.00, aeroplane +0.01
best classes: tv +0.01, car +0.02, bird +0.05, sheep +0.09, cat +0.10, cow +0.10, dog +0.12, person +0.18

=== context n=22691
new-n|seed|raw   | 15: @.55 0.191 glob 0.325 oracle/item 0.393 fp% 0.08 fn% 0.80 | xl: @.55 0.211 glob 0.269 oracle/item 0.327 fp% 0.26 fn% 0.58
new-n|R2|raw     | 15: @.55 0.374 glob 0.375 oracle/item 0.419 fp% 0.42 fn% 0.32 | xl: @.55 0.296 glob 0.297 oracle/item 0.336 fp% 0.43 fn% 0.34
new-n|R2|g       | 15: @.55 0.377 glob 0.378 oracle/item 0.423 fp% 0.41 fn% 0.33 | xl: @.55 0.296 glob 0.297 oracle/item 0.337 fp% 0.43 fn% 0.35
new-g|seed|raw   | 15: @.55 0.287 glob 0.445 oracle/item 0.521 fp% 0.09 fn% 0.68 | xl: @.55 0.243 glob 0.335 oracle/item 0.396 fp% 0.16 fn% 0.65
new-g|R2|g       | 15: @.55 0.507 glob 0.507 oracle/item 0.550 fp% 0.35 fn% 0.18 | xl: @.55 0.382 glob 0.385 oracle/item 0.426 fp% 0.37 fn% 0.30
new-n|R2|g size: [0.00,0.02) n=1948 15 0.151 xl 0.117 d -0.034; [0.02,0.10) n=7165 15 0.262 xl 0.201 d -0.060; [0.10,0.30) n=7807 15 0.368 xl 0.306 d -0.062; [0.30,1.01) n=5771 15 0.368 xl 0.328 d -0.040
new-g|R2|g size: [0.00,0.02) n=1948 15 0.225 xl 0.170 d -0.054; [0.02,0.10) n=7165 15 0.398 xl 0.293 d -0.105; [0.10,0.30) n=7807 15 0.602 xl 0.453 d -0.149; [0.30,1.01) n=5771 15 0.651 xl 0.460 d -0.191
worst classes: snow -0.47, ceiling -0.35, sign -0.28, floor -0.25, curtain -0.24, window -0.23, fence -0.22, bed -0.22, food -0.20, mountain -0.19, bottle -0.18, sofa -0.18
best classes: bird +0.04, track +0.05, cow +0.06, road +0.08, cat +0.09, dog +0.11, sheep +0.12, person +0.16

=== coco n=9816
new-n|seed|raw   | 15: @.55 0.339 glob 0.420 oracle/item 0.525 fp% 0.10 fn% 0.67 | xl: @.55 0.368 glob 0.383 oracle/item 0.468 fp% 0.26 fn% 0.42
new-n|R2|raw     | 15: @.55 0.481 glob 0.481 oracle/item 0.530 fp% 0.37 fn% 0.23 | xl: @.55 0.432 glob 0.433 oracle/item 0.469 fp% 0.41 fn% 0.20
new-n|R2|g       | 15: @.55 0.483 glob 0.483 oracle/item 0.535 fp% 0.36 fn% 0.24 | xl: @.55 0.431 glob 0.432 oracle/item 0.468 fp% 0.41 fn% 0.21
new-g|seed|raw   | 15: @.55 0.374 glob 0.470 oracle/item 0.571 fp% 0.09 fn% 0.63 | xl: @.55 0.365 glob 0.413 oracle/item 0.495 fp% 0.15 fn% 0.51
new-g|R2|g       | 15: @.55 0.532 glob 0.532 oracle/item 0.584 fp% 0.26 fn% 0.19 | xl: @.55 0.465 glob 0.466 oracle/item 0.505 fp% 0.33 fn% 0.19
new-n|R2|g size: [0.00,0.02) n=1492 15 0.237 xl 0.184 d -0.053; [0.02,0.10) n=4016 15 0.420 xl 0.359 d -0.061; [0.10,0.30) n=2742 15 0.548 xl 0.542 d -0.005; [0.30,1.01) n=1566 15 0.522 xl 0.563 d +0.041
new-g|R2|g size: [0.00,0.02) n=1492 15 0.322 xl 0.232 d -0.090; [0.02,0.10) n=4016 15 0.534 xl 0.452 d -0.082; [0.10,0.30) n=2742 15 0.704 xl 0.648 d -0.057; [0.30,1.01) n=1566 15 0.684 xl 0.656 d -0.028
worst classes: sports ball -0.39, tennis racket -0.37, stop sign -0.29, baseball glove -0.27, skateboard -0.22, umbrella -0.21, bed -0.20, broccoli -0.18, potted plant -0.17, tv -0.17, vase -0.17, bottle -0.16
best classes: traffic light +0.08, bear +0.08, oven +0.08, cat +0.09, sheep +0.10, person +0.11, hair drier +0.12, toaster +0.16
```
