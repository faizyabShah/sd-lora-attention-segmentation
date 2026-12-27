#!/bin/bash
# one eval array task of run 113: line SLURM_ARRAY_TASK_ID+1 of tasks.txt = src:shard:num_shards
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
IFS=: read s k n < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" /home/shafa/sg_comp/tmp/r113/tasks.txt)
python scripts/jc_sd113.py eval --src "$s" --shard "$k" --num-shards "$n"
