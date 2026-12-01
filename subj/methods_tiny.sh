#!/bin/zsh
# New subject-expert training methods, tiny CPU model, TRUE subject labels (routing is not the question).
# Reference runs (oracle_tiny*.sh): T_orc (gated hybrid), T_sh (shuffled), T_moe (MoE 8x384), T_moeL (MoE 8x384 + label input)
#   T_gd  : gated hybrid + general expert dropped on 25% of tokens in training (idea 2)
#   T_sf  : gated hybrid, subject experts alone for the first 25% of training, then general joins (idea 3)
#   T_ab  : MoE 8x384 base + output subject bank (8x128, true label) trained to fill the gap between the base's fixed
#           prediction and the true token; eval logits = base + w * correction (autoguidance scan over w)
#   T_abt : same gap-filling bank but per-token routed (identical params/compute) -> fair control for T_ab
export DEV=cpu OMP_NUM_THREADS=2
while pgrep -f "oracle_tiny" >/dev/null; do sleep 20; done
M="--d 128 --layers 2 --heads 4 --T 128 --steps 3000 --bs 16 --out runs/tiny.jsonl"
H="--ffn hybrid --lam_mode warm --lam_src gen --hid 256 --subj_hid 128 --subj label"
B="--out_boost --hid 384 --subj_hid 128"
{
for s in 0 1; do
echo "python3 subj_moe.py $H --gen_drop 0.25 $M --seed $s --tag T_gd_s$s > runs/T_gd_s$s.log 2>&1"
echo "python3 subj_moe.py $H --subj_first 0.25 $M --seed $s --tag T_sf_s$s > runs/T_sf_s$s.log 2>&1"
echo "python3 subj_moe.py --out_subj cluster --doc_route lab8 $B $M --seed $s --tag T_ab_s$s > runs/T_ab_s$s.log 2>&1"
echo "python3 subj_moe.py --out_subj token $B $M --seed $s --tag T_abt_s$s > runs/T_abt_s$s.log 2>&1"
done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h -E "RESULT|^AG" runs/T_*.log | cut -c1-100
