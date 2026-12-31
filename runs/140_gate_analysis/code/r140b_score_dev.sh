#!/bin/bash
# usage: r140_score_dev.sh <ds> <dir> [<ds> <dir> ...]
source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs
export ONLY=cur,mo10,P2,P4,Lmin,P4Lmin,mo10Lmin
while [ $# -ge 2 ]; do
  P=(); for k in mo10 P2 P4 Lmin P4Lmin mo10Lmin; do P+=("$k isg:cur isg"); done
  python xjs.py $1 xg140b/$2 "${P[@]}" 2>&1 | grep -v Warn | grep -E "images|isg|iSeg"
  python xga140.py xg140b/$2
  shift 2
done
