#!/bin/zsh
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --seed 0 --out runs/conf.jsonl --route group --n_clusters 8"
GSHARE=40 python3 subj_moe.py ${=A} --tag SH40_c0 > runs/SH40_c0.log 2>&1 &
CONFLICT=500 GSHARE=40 python3 subj_moe.py ${=A} --tag SH40_c500 > runs/SH40_c500.log 2>&1 &
wait
CONFLICT=2000 GSHARE=40 python3 subj_moe.py ${=A} --tag SH40_c2000 > runs/SH40_c2000.log 2>&1 &
CONFLICT=100 python3 subj_moe.py ${=A} --tag D100_grp > runs/D100_grp.log 2>&1 &
wait
CONFLICT=100 python3 subj_moe.py ${=A/--route group --n_clusters 8/} --tag D100_flat > runs/D100_flat.log 2>&1 &
CONFLICT=100 GSHARE=40 python3 subj_moe.py ${=A} --tag SH40_c100 > runs/SH40_c100.log 2>&1 &
wait
