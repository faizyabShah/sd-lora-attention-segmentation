#!/bin/bash
# Run 100 part A smoke: a few non-primary items per set, scoring on photos whose maps all exist, report.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
source /home/shafa/sg_comp/tmp/r52/env.sh
export R100_WORK=/home/shafa/sg_comp/jc_r100_smoke R100_OUT=runs/100_classes_given/smoke
P='python scripts/jc_r100.py'
$P cap --src voc --limit 3
$P cap --src context --limit 2
$P cap --src coco --limit 2
for s in voc context coco; do $P score --src $s --limit 12 --workers 4; done
$P report --boot 50
