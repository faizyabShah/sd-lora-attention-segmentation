#!/bin/bash
#SBATCH -p gpu -n 1 -c 8 --gres=gpu:1 --mem 60G -t 600 -J r117scr -a 0-7%4 -x neumann -o /home/shafa/sg_comp/tmp/r117/screen_%A_%a.log
source /home/shafa/sg_comp/tmp/r52/env.sh
cd /home/shafa/sd-lora-attention-segmentation
python /home/shafa/sg_comp/tmp/r117/screen117.py $SLURM_ARRAY_TASK_ID 8
