#!/bin/bash
# Run 90 full: jobs -> pass (2 shards) -> measure -> fit; items; capture (4 shards) -> score -> report. Resumable.
set -e
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
S='export NEG90_WORK=/home/shafa/sg_comp/jc_neg90 D166_WORK=/home/shafa/sg_comp/jc_neg90/dev D166_GUIDED=R2 D166_CRF='
L=/home/shafa/sg_comp/tmp/r90; P=scripts/jc_neg90.py
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 11:30:00"; C="-p cpu -c 16 --mem 64G -t 11:30:00"
J=$(sbatch --parsable -p cpu -c 2 --mem 16G -t 1:00:00 -J r90-jobs -o $L/jobs.%j.log --wrap "$T && $S && python $P jobs && python $P items")
PS=""
for s in 0 1; do PS="$PS:$(sbatch --parsable $G -d afterok:$J -J r90-pass-$s -o $L/pass_$s.%j.log --wrap "$T && $S && python $P pass --shard $s --num-shards 2")"; done
F=$(sbatch --parsable $C -d afterok$PS -J r90-fit -o $L/fit.%j.log --wrap "$T && $S && python $P measure --workers 16 && python $P fit")
CS=""
for s in 0 1 2 3; do CS="$CS:$(sbatch --parsable $G -d afterok:$F -J r90-cap-$s -o $L/cap_$s.%j.log --wrap "$T && $S && python $P capture --shard $s --num-shards 4")"; done
R=$(sbatch --parsable $C -d afterok$CS -J r90-report -o $L/report.%j.log --wrap "$T && $S && python $P score --workers 16 && python $P report")
echo "jobs $J pass$PS fit $F capture$CS report $R"
