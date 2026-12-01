#!/bin/zsh
# After next_q. Memory cap 10 GB: tiny pairs together, anything bigger one at a time. Label fed to both arms, same parameters.
while pgrep -f "next_q.sh" > /dev/null; do sleep 60; done
T="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --steps 10000 --experts 88 --out runs/conf.jsonl"
G="--route group --n_clusters 8"
# 1. replicate the tiny maximum-conflict result on seeds 1 and 2
for s in 1 2; do
CONFLICT=3700 python3 subj_moe.py ${=T} --seed $s --tag CEILT_flat_s$s > runs/CEILT_flat_s$s.log 2>&1 &
CONFLICT=3700 python3 subj_moe.py ${=T} --seed $s ${=G} --tag CEILT_grp_s$s > runs/CEILT_grp_s$s.log 2>&1 &
wait
done
# 2. which kind of capacity removes the win? heavy conflict (2000), tiny model made deeper (4 layers) or wider (d256), one change at a time
D="--d 128 --layers 4 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --steps 10000 --experts 88 --seed 0 --out runs/conf.jsonl"
Wd="--d 256 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --steps 10000 --experts 88 --seed 0 --out runs/conf.jsonl"
CONFLICT=2000 python3 subj_moe.py ${=D} --tag DEEP_flat > runs/DEEP_flat.log 2>&1
CONFLICT=2000 python3 subj_moe.py ${=D} ${=G} --tag DEEP_grp > runs/DEEP_grp.log 2>&1
CONFLICT=2000 python3 subj_moe.py ${=Wd} --tag WIDE_flat > runs/WIDE_flat.log 2>&1
CONFLICT=2000 python3 subj_moe.py ${=Wd} ${=G} --tag WIDE_grp > runs/WIDE_grp.log 2>&1
