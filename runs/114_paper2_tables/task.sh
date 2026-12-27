#!/bin/bash
# one run 114 eval task: line SLURM_ARRAY_TASK_ID+1 of tasks.txt = src:shard:num_shards
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
IFS=: read s k n < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" /home/shafa/sg_comp/tmp/r114/tasks.txt)
python scripts/jc_d114.py eval --src "$s" --shard "$k" --num-shards "$n"
