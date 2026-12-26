#!/bin/bash
# Run 108 full chain (runs/108_sdxl_lab/PLAN.md). afterok dependencies. GPU nodes erdos, wald, renyi (QOS: 4 GPUs).
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_xl108.py'; L=/home/shafa/sg_comp/tmp/r108
G="-p gpu --gres=gpu:1 -c 4 --mem 64G -t 12:00:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 48 --mem 128G -t 11:30:00 -n 1 --chdir $PWD"
C1="-p cpu -c 4 --mem 48G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
SEL() { echo "$P score --stage $1 --workers 46 && $P select --stage $1"; }
IT=$(sb "" x8_items "$C1" "$P items"); echo items $IT
HC=(); for k in 0 1; do HC+=($(sb "$IT" x8_hcap "$G" "$P hcap --shard $k --num-shards 2")); done
HF=$(sb "$(join ${HC[@]})" x8_hfit "$C1" "$P hfit"); echo hfit $HF
DA=(); for k in 0 1 2 3; do DA+=($(sb "$HF" x8_devA "$G" "$P dev --stage A --shard $k --num-shards 4")); done
SA=$(sb "$(join ${DA[@]})" x8_selA "$C" "$(SEL A)"); echo selA $SA
PR=(); for k in 0 1; do PR+=($(sb "" x8_prof "$G" "$P prof --shard $k --num-shards 2")); done
FT=(); for mods in 0,1,2,3 4,5,6,7 8,9,10,11 12,13,14; do FT+=($(sb "$(join ${PR[@]})" x8_gfit "$C1" "$P gfit --mods $mods")); done
DB=(); for k in 0 1 2 3; do DB+=($(sb "$SA:$(join ${FT[@]})" x8_devB "$G" "$P dev --stage B --shard $k --num-shards 4")); done
SB=$(sb "$(join ${DB[@]})" x8_selB "$C" "$(SEL B)"); echo selB $SB
SC=()
for spec in voc:2 context:10 coco:5 gvoc:1 gcoco:2; do
  src=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sb "$SB" x8_eval_$src "$G" "$P eval --src $src --shard $k --num-shards $n")); done
  case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
  SC+=($(sb "$(join ${E[@]})" x8_sc_$src "$C" "D166_WORK=/home/shafa/sg_comp/jc_xl108/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 46"))
done
RP=$(sb "$(join ${SC[@]})" x8_report "$C" "$P report"); echo report $RP
