#!/bin/zsh
# Adaptive branching (split an expert only where its tokens' gradients conflict), tiny 10k-step model on the GPU.
# Baselines on the same device: G_moe 4.0274, G_moeL 4.0232.
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 384 --seed 0 --ffn abranch --split_every 250 --split_window 0.02,0.6 --out runs/tiny10k_gpu.jsonl"
python3 subj_moe.py ${=M} --split_mode learned --tag AB_learned_s0 > runs/AB_learned_s0.log 2>&1 &
python3 subj_moe.py ${=M} --split_mode subject --doc_route lab8 --split_thresh 0 --tag AB_subject_s0 > runs/AB_subject_s0.log 2>&1 &
wait
