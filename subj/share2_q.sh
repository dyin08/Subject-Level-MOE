#!/bin/zsh
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --out runs/conf.jsonl"
G="--route group --n_clusters 8"
CONFLICT=2000 GSHARE=40 python3 subj_moe.py ${=B} ${=G} --seed 1 --tag SH40_c2000_s1 > runs/SH40_c2000_s1.log 2>&1 &
CONFLICT=2000 GSHARE=40 python3 subj_moe.py ${=B} ${=G} --seed 2 --tag SH40_c2000_s2 > runs/SH40_c2000_s2.log 2>&1 &
wait
CONFLICT=100 python3 subj_moe.py ${=B} --seed 1 --tag D100_flat_s1 > runs/D100_flat_s1.log 2>&1 &
CONFLICT=100 GSHARE=40 python3 subj_moe.py ${=B} ${=G} --seed 1 --tag SH40_c100_s1 > runs/SH40_c100_s1.log 2>&1 &
wait
CONFLICT=100 python3 subj_moe.py ${=B} --seed 2 --tag D100_flat_s2 > runs/D100_flat_s2.log 2>&1 &
CONFLICT=100 GSHARE=40 python3 subj_moe.py ${=B} ${=G} --seed 2 --tag SH40_c100_s2 > runs/SH40_c100_s2.log 2>&1 &
wait
