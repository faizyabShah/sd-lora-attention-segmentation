#!/bin/bash
#SBATCH -p gpu -n 1 -c 8 --gres=gpu:1 --mem 60G -t 600 -J r117prof -x neumann -o /home/shafa/sg_comp/tmp/r117/prof_%A_%a.log
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
cd /home/shafa/sd-lora-attention-segmentation
N=${NS:-4}; K=${SLURM_ARRAY_TASK_ID:-0}
python scripts/jc_ref117.py prof --bb sd15 --t 100 --shard $K --num-shards $N ${LIMIT:+--limit $LIMIT}
python scripts/jc_ref117.py pmean --bb sd15 --t 100 --shard $K --num-shards $N ${LIMIT:+--limit $LIMIT}
