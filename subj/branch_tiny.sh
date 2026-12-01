#!/bin/zsh
# Branching MoE, tiny CPU model (same as the other tiny tests; flat baseline = T_moe, 8 x 384).
# One expert per layer at the start; every expert splits in two at 15%, 30%, 45% of training (1->2->4->8),
# children inherit the parent's weights + optimizer state. Final model: 8 x 384, one active per token = flat MoE.
#   T_brA : all splits learned per token from the hidden state
#   T_brB : top 2 levels decided by the TRUE subject (learned grouping of the 8 subjects into 4 branches), last level per token
#   T_brS : all 3 levels by subject -> pure subject experts that inherited general knowledge from a shared root
export DEV=cpu OMP_NUM_THREADS=2
while pgrep -f "oracle_tiny|methods_tiny" >/dev/null; do sleep 20; done
M="--d 128 --layers 2 --heads 4 --T 128 --steps 3000 --bs 16 --hid 384 --ffn branch --out runs/tiny.jsonl"
{
for s in 0 1; do
echo "python3 subj_moe.py $M --seed $s --tag T_brA_s$s > runs/T_brA_s$s.log 2>&1"
echo "python3 subj_moe.py $M --branch_subj 2 --doc_route lab8 --seed $s --tag T_brB_s$s > runs/T_brB_s$s.log 2>&1"
echo "python3 subj_moe.py $M --branch_subj 3 --doc_route lab8 --seed $s --tag T_brS_s$s > runs/T_brS_s$s.log 2>&1"
done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/T_*.log | cut -c1-80
