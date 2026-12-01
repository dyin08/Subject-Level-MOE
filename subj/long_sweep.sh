#!/bin/zsh
# Longer training (9000 steps, ~55M tokens, no data repeats) so the model becomes capacity-limited:
# at 3000 steps dense ~ MoE (3.952 vs 3.932), so reallocating capacity by subject cannot matter much.
C="--steps 9000 --bs 24"
D="--ffn delta --hid 488 --subj doc"
{
echo "python3 subj_moe.py --ffn moe --route token $C --seed 0 --tag L_token_s0 --save ckpt/L_token_s0.pt --out runs/long.jsonl > runs/L_token_s0.log 2>&1"
echo "python3 subj_moe.py $D --doc_route pfx8 $C --seed 0 --tag L_pfxd_s0 --save ckpt/L_pfxd_s0.pt --out runs/long.jsonl > runs/L_pfxd_s0.log 2>&1"
echo "python3 subj_moe.py --ffn moe --route token --cl_embed pfx8 $C --seed 0 --tag L_pfxe_s0 --save ckpt/L_pfxe_s0.pt --out runs/long.jsonl > runs/L_pfxe_s0.log 2>&1"
echo "python3 subj_moe.py $D --doc_route pfxsh8 $C --seed 0 --tag L_pfxdsh_s0 --save ckpt/L_pfxdsh_s0.pt --out runs/long.jsonl > runs/L_pfxdsh_s0.log 2>&1"
echo "python3 subj_moe.py --ffn dense $C --seed 0 --tag L_dense_s0 --out runs/long.jsonl > runs/L_dense_s0.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/L_*.log | cut -c1-90
