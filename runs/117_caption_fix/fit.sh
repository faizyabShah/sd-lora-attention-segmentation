#!/bin/bash
#SBATCH -p gpu -n 1 -c 8 --gres=gpu:1 --mem 80G -t 600 -J r117fit -x neumann -o /home/shafa/sg_comp/tmp/r117/fit_%j.log
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
cd /home/shafa/sd-lora-attention-segmentation
python scripts/jc_ref117.py fit --bb sd15 --t 100
