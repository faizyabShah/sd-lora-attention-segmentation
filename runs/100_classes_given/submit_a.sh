#!/bin/bash
# Run 100 part A full chain (SD 1.5): capture non-primary items -> semantic scoring per set -> report.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_r100.py'; L=/home/shafa/sg_comp/tmp/r100
G="-p gpu --gres=gpu:1 -c 4 --mem 64G -t 6:00:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 24 --mem 96G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
SC=()
for spec in voc:1 context:2 coco:2; do
  s=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sb "" r100cap_$s "$G" "$P cap --src $s --shard $k --num-shards $n")); done
  SC+=($(sb "$(join ${E[@]})" r100sc_$s "$C" "$P score --src $s --workers 22"))
done
RP=$(sb "$(join ${SC[@]})" r100report "$C" "$P report"); echo report $RP
