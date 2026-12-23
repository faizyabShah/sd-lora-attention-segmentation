#!/bin/bash
# Run 105 smoke (renyi A100): emb copy, 6 profile photos, fits, 4 AUC items, 2 dev items per stage, select, 3 eval items per set.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
source /home/shafa/sg_comp/tmp/r52/env.sh
export FX105_WORK=/home/shafa/sg_comp/jc_flux105_smoke FX105_OUT=runs/105_flux_labelfree_neg/smoke
P='python scripts/jc_flux105.py'
$P emb
$P prof --smoke
$P fit --smoke
$P auc --limit 4; $P aucreport
for s in 3 4; do $P dev --stage $s --limit 2; $P score --stage $s --workers 4; $P select --stage $s --boot 50; done
for s in voc context coco; do $P cap --src $s --limit 3; $P sem --src $s --limit 3 --workers 2; done
$P report --boot 50 || echo "report: few or no photos with every map (expected in smoke)"
$P compare --boot 50
du -sh $FX105_WORK/prof; ls $FX105_WORK/prof | head -3
