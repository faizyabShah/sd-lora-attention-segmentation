#!/bin/bash
# usage: r140_score_dev.sh <ds> <dir> [<ds> <dir> ...]
source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs
export ONLY=cur,oG,oP,oN,oPN,L,IN,IP,INP,g2,g8,JQ
while [ $# -ge 2 ]; do
  P=(); for k in oG oP oN oPN L IN IP INP g2 g8 JQ; do P+=("$k isg:cur isg"); done
  python xjs.py $1 xg140/$2 "${P[@]}" 2>&1 | grep -v Warn | grep -E "images|isg|iSeg"
  python xga140.py xg140/$2
  shift 2
done
