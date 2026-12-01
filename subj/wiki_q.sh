#!/bin/zsh
while pgrep -f "tag LONG_" > /dev/null; do sleep 60; done
export DATADIR=data_wiki
B="--subjects en,fr,es,de,it,pt,nl,sv --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --seed 0 --out runs/wiki.jsonl"
G="--route group --n_clusters 8"
python3 subj_moe.py ${=B} --tag WK_flat > runs/WK_flat.log 2>&1 &
python3 subj_moe.py ${=B} ${=G} --tag WK_grp > runs/WK_grp.log 2>&1 &
wait
GSHARE=40 python3 subj_moe.py ${=B} ${=G} --tag WK_mixed > runs/WK_mixed.log 2>&1 &
python3 subj_moe.py ${=B/--cl_embed lab8/} --tag WK_flat_nolabel > runs/WK_flat_nolabel.log 2>&1 &
wait
