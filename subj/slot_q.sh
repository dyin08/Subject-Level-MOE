#!/bin/zsh
# EITHER/OR test, tiny GPU model, true labels, 10k steps, seed 0. Per token the router picks exactly ONE expert out of
# 9 candidates: 8 general experts or "this document's subject expert" (8 subject experts exist, one per subject).
#   S1_label : subject expert = true subject          S1_rand : subject expert = random id per document
#   F16L     : flat per-token MoE with 16 experts + label as input (same parameters, same one-expert compute)
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 384 --seed 0 --out runs/plan.jsonl"
{
echo "python3 subj_moe.py $M --ffn slot --slot_k 1 --subj label --tag S1_label_s0 > runs/S1_label_s0.log 2>&1"
echo "python3 subj_moe.py $M --ffn moe --experts 16 --cl_embed lab8 --tag F16L_s0 > runs/F16L_s0.log 2>&1"
echo "python3 subj_moe.py $M --ffn slot --slot_k 1 --subj doc --doc_route pfxsh8 --tag S1_rand_s0 > runs/S1_rand_s0.log 2>&1"
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
