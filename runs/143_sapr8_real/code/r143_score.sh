#!/bin/bash
sleep 60; source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs; python xrs143.py $1 xg143/$1 2>&1 | grep -v Warn
