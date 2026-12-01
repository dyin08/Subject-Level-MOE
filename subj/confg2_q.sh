#!/bin/zsh
# Replicate subject-grouped vs flat 88 experts on conflicting data (seeds 1,2); random-group control; grouped on the original data.
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --out runs/conf.jsonl"
G="--route group --n_clusters 8"
{
echo "CONFLICT=2000 python3 subj_moe.py $A $G --doc_route lab8 --seed 1 --tag XGRP88_s1 > runs/XGRP88_s1.log 2>&1"
echo "CONFLICT=2000 python3 subj_moe.py $A --seed 1 --tag X88L_s1 > runs/X88L_s1.log 2>&1"
echo "CONFLICT=2000 python3 subj_moe.py $A $G --doc_route pfxsh8 --seed 0 --tag XGRPrand88_s0 > runs/XGRPrand88_s0.log 2>&1"
echo "python3 subj_moe.py $A $G --doc_route lab8 --seed 0 --tag OGRP88_s0 > runs/OGRP88_s0.log 2>&1"
echo "CONFLICT=2000 python3 subj_moe.py $A $G --doc_route lab8 --seed 2 --tag XGRP88_s2 > runs/XGRP88_s2.log 2>&1"
echo "CONFLICT=2000 python3 subj_moe.py $A --seed 2 --tag X88L_s2 > runs/X88L_s2.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
