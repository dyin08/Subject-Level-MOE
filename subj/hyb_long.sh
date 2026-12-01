#!/bin/zsh
# Hybrid, fair version: full-width per-token MoE (8 x 512) PLUS a subject bank (8 x 256) chosen by the document-memory
# cluster (pfx8), always on (lambda = 1). Compute per token: 512 + 256 hidden units.
# Control: per-token MoE with 8 x 768 experts = identical parameters and identical per-token compute.
C="--steps 6000 --bs 24"
H="--ffn hybrid --subj doc --lam_mode one --subj_hid 256"
{
echo "python3 subj_moe.py $H --doc_route pfx8 $C --seed 0 --tag H_pfx_s0 --save ckpt/H_pfx_s0.pt --out runs/hyblong.jsonl > runs/H_pfx_s0.log 2>&1"
echo "python3 subj_moe.py --ffn moe --route token --hid 768 $C --seed 0 --tag H_tok768_s0 --out runs/hyblong.jsonl > runs/H_tok768_s0.log 2>&1"
echo "python3 subj_moe.py $H --doc_route pfxsh8 $C --seed 0 --tag H_sh_s0 --out runs/hyblong.jsonl > runs/H_sh_s0.log 2>&1"
echo "python3 subj_moe.py --ffn moe --route token --hid 768 --cl_embed pfx8 $C --seed 0 --tag H_tok768E_s0 --out runs/hyblong.jsonl > runs/H_tok768E_s0.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/H_*.log | cut -c1-90
