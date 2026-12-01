#!/bin/zsh
# Early-split branching on the GPU (tiny 10k-step model). The 15/30/45% schedule left the 8 final experts only about half
# a training run; here experts split at 2/5/10%. Flat MoE and MoE+label re-run on the same device for a fair comparison.
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 384 --seed 0 --out runs/tiny10k_gpu.jsonl"
R="--ffn branch --branch_at 0.02,0.05,0.1"
{
echo "python3 subj_moe.py --ffn moe --route token $M --tag G_moe_s0 > runs/G_moe_s0.log 2>&1"
echo "python3 subj_moe.py --ffn moe --route token --cl_embed lab8 $M --tag G_moeL_s0 > runs/G_moeL_s0.log 2>&1"
echo "python3 subj_moe.py $R $M --tag G_brA_s0 > runs/G_brA_s0.log 2>&1"
echo "python3 subj_moe.py $R --branch_subj 2 --doc_route lab8 $M --tag G_brB_s0 > runs/G_brB_s0.log 2>&1"
echo "python3 subj_moe.py $R --branch_subj 3 --doc_route lab8 $M --tag G_brS_s0 > runs/G_brS_s0.log 2>&1"
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
