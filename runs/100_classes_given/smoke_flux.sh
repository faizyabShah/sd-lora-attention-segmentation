#!/bin/bash
# Run 100 part B smoke (renyi A100): embeddings, 2 dev items per stage, select, 3 eval items per set, semantic scoring, report.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
source /home/shafa/sg_comp/tmp/r52/env.sh
export FX100_WORK=/home/shafa/sg_comp/jc_flux100_smoke FX100_OUT=runs/100_classes_given/smoke
P='python scripts/jc_flux100.py'
nvidia-smi --query-gpu=name,memory.total --format=csv
$P emb
for s in 1 2; do $P dev --stage $s --limit 2; $P score --stage $s --workers 4; $P select --stage $s --boot 50; done
for s in voc context coco; do $P cap --src $s --limit 3; $P sem --src $s --limit 3 --workers 2; done
$P report --boot 50 || echo "report: no photos shared with part A yet (expected in smoke)"
python - <<'PY'
import torch; print('max GPU memory GB', torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 'n/a')
PY
