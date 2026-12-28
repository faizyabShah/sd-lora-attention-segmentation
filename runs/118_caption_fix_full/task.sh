#!/bin/bash
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
IFS=: read s k n < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" /home/shafa/sg_comp/tmp/r118/tasks.txt)
python scripts/jc_d118.py eval --src "$s" --shard "$k" --num-shards "$n"
