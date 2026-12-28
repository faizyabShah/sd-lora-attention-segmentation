#!/bin/bash
# run 115 smoke: 2 items / photos of VOC per method with the smoke gates (6 VOC items); NERVE's walk from run 114's seeds
set -e
L=/home/shafa/sg_comp/tmp/r115
E='source ~/.bashrc && export BRACE_CACHE_DIR=/home/shafa/sg_comp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 && cd /home/shafa/sd-lora-attention-segmentation'
P='export LAB85_WORK=/home/shafa/sg_comp/jc_base115_smoke LAB85_GATE=/home/shafa/sg_comp/jc_gate115_smoke LAB85_W66=/home/shafa/sg_comp/jc_d114 LAB85_SEEDS=n,ours'
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 0:40:00 -x renyi"
sbatch --parsable $G -J s115 -o $L/smoke_methods_%j.log --wrap "$E && $P && conda activate /home/sidna/miniconda3/envs/diffseg && python scripts/jc_diffseg85.py --set voc --limit 2 && conda activate iseg && python scripts/jc_iseg85.py --set voc --limit 2 && conda activate /home/sidna/miniconda3/envs/nerve && python scripts/jc_nerve85.py --set voc --limit 2"
