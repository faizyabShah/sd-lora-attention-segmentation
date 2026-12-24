#!/bin/bash
# Run 106 smoke (one V100): emb copy, 2 dev items (both sigmas, 24 arms), score, select, read-out table, 2 eval items per set.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
source /home/shafa/sg_comp/tmp/r52/env.sh
export FX106_WORK=/home/shafa/sg_comp/jc_flux106_smoke FX106_OUT=runs/106_flux_goca_base/smoke
P='python scripts/jc_flux106.py'
$P emb
$P dev --stage 3 --limit 2; $P score --stage 3 --workers 4; $P select --stage 3 --boot 50; $P rotable --boot 50
for s in voc context coco; do $P cap --src $s --limit 2; $P sem --src $s --limit 2 --workers 2; done
$P report --boot 50 || echo "report: few or no photos with every map (expected in smoke)"
$P compare
