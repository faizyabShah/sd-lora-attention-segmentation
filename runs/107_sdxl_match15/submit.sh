#!/bin/bash
# Run 107 full chain (runs/107_sdxl_match15/PLAN.md). afterok dependencies. GPU nodes erdos, wald, renyi (QOS: 4 GPUs).
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_xl107.py'; L=/home/shafa/sg_comp/tmp/r107
G="-p gpu --gres=gpu:1 -c 4 --mem 64G -t 12:00:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 48 --mem 128G -t 11:30:00 -n 1 --chdir $PWD"
C1="-p cpu -c 4 --mem 48G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
SEL() { echo "$P score --stage $1 --workers 46 && $P select --stage $1"; }
DEV() { local dep=$1 s=$2 D=(); for k in 0 1 2 3; do D+=($(sb "$dep" x7_dev$s "$G" "$P dev --stage $s --shard $k --num-shards 4")); done; join ${D[@]}; }
S1=$(sb "$(DEV "" 1)" x7_sel1 "$C" "$(SEL 1)"); echo sel1 $S1
PR=(); for k in 0 1 2 3; do PR+=($(sb "$S1" x7_prof "$G" "$P prof --shard $k --num-shards 4")); done
FT=(); for mods in 0,1,2 3,4,5 6,7,8 9,10,11; do FT+=($(sb "$(join ${PR[@]})" x7_fit "$C1" "$P fit --mods $mods")); done
S2=$(sb "$(DEV "$S1" 2)" x7_sel2 "$C" "$(SEL 2)"); echo sel2 $S2
S3=$(sb "$(DEV "$S2:$(join ${FT[@]})" 3)" x7_sel3 "$C" "$(SEL 3)"); echo sel3 $S3
SC=()
for spec in voc:2 context:10 coco:5 gvoc:1 gcoco:2; do
  src=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sb "$S3" x7_eval_$src "$G" "$P eval --src $src --shard $k --num-shards $n")); done
  case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
  SC+=($(sb "$(join ${E[@]})" x7_sc_$src "$C" "D166_WORK=/home/shafa/sg_comp/jc_xl107/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 46"))
done
RP=$(sb "$(join ${SC[@]})" x7_report "$C" "$P report"); echo report $RP
