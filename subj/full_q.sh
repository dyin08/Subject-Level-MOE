#!/bin/zsh
B="--layers 4 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8 --steps 9000 --seed 0 --out runs/conf.jsonl"
CONFLICT=2000 python3 subj_moe.py ${=B} --tag FX32_flat > runs/FX32_flat.log 2>&1 &
CONFLICT=2000 GSHARE=16 python3 subj_moe.py ${=B} --route group --n_clusters 8 --tag FX32_mixed > runs/FX32_mixed.log 2>&1 &
wait
