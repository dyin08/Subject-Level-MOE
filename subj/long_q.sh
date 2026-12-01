#!/bin/zsh
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 30000 --seed 0 --out runs/conf.jsonl"
python3 subj_moe.py ${=B} --tag LONG_flat > runs/LONG_flat.log 2>&1 &
GSHARE=40 python3 subj_moe.py ${=B} --route group --n_clusters 8 --tag LONG_mixed > runs/LONG_mixed.log 2>&1 &
wait
