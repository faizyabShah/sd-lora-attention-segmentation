#!/bin/bash
# usage: r144_score.sh <ds> <dir>   (pooled dev; no iSeg)
sleep 60; source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs
export ONLY=cur,LcPg8,CWp,CW,CWn,CWnS,WS,CWS,PC
P=(); for k in LcPg8 CWp CW CWn CWnS WS CWS PC; do P+=("$k isg:cur isg"); done
python xjs.py $1 xg144/$2 /nonexistent "${P[@]}" 2>&1 | grep -v Warn | grep -E "images|isg"
python xga140.py xg144/$2 2>/dev/null | head -12
