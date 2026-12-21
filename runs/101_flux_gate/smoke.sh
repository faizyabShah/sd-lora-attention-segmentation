#!/bin/bash
# Run 101 smoke (renyi A100): embeddings, 6 profile photos, fits, 2 dev items per stage, select, 3 eval items per set, sem, report.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
source /home/shafa/sg_comp/tmp/r52/env.sh
export FX101_WORK=/home/shafa/sg_comp/jc_flux101_smoke FX101_OUT=runs/101_flux_gate/smoke
P='python scripts/jc_flux101.py'
nvidia-smi --query-gpu=name,memory.total --format=csv
$P emb
$P prof --smoke
$P fit --smoke
for s in 3 4; do $P dev --stage $s --limit 2; $P score --stage $s --workers 4; $P select --stage $s --boot 50; done
for s in voc context coco; do $P cap --src $s --limit 3; $P sem --src $s --limit 3 --workers 2; done
$P report --boot 50 || echo "report: few or no photos with every map (expected in smoke)"
du -sh $FX101_WORK/prof
