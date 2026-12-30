#!/bin/bash
E="source /home/shafa/sg_comp/tmp/r52/env.sh && cd /home/shafa/sg_comp/tmp/cs && export VOCSET=conf"
I="source /home/shafa/miniconda3/etc/profile.d/conda.sh && conda activate iseg && export BRACE_CACHE_DIR=/home/shafa/sg_comp/tmp/cs/icc HF_HUB_OFFLINE=1 VOCSET=conf && cd /home/shafa/sg_comp/tmp/cs"
G="-p gpu --gres=gpu:1 -x neumann,renyi -c 8 --mem 60G -n 1 -t 3:00:00"
a=$(sbatch --parsable $G -J c123-m0 -o /home/shafa/sg_comp/tmp/cs/c123m0_%j.log --wrap "$E && python voc_mc.py --out /home/shafa/sg_comp/tmp/cs/voc100c --shard 0/2")
b=$(sbatch --parsable $G -J c123-m1 -o /home/shafa/sg_comp/tmp/cs/c123m1_%j.log --wrap "$E && python voc_mc.py --out /home/shafa/sg_comp/tmp/cs/voc100c --shard 1/2")
c=$(sbatch --parsable --dependency=afterok:$a:$b $G -J c123-f -o /home/shafa/sg_comp/tmp/cs/c123f_%j.log --wrap "$E && python voc_feats.py /home/shafa/sg_comp/tmp/cs/voc100c")
d=$(sbatch --parsable --dependency=afterok:$a $G -J c123-it -o /home/shafa/sg_comp/tmp/cs/c123it_%j.log --wrap "$I && python /home/shafa/sd-lora-attention-segmentation/scripts/jc_iseg44.py prep; python iseg100.py labels && python iseg100.py tag 0 1 && python iseg100.py given 0 1")
echo $a $b $c $d
