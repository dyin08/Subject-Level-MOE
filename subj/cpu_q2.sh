#!/bin/zsh
# All remaining tiny CPU runs in one queue (3 at a time).
export DEV=cpu OMP_NUM_THREADS=2
M="--d 128 --layers 2 --heads 4 --T 128 --steps 3000 --bs 16 --out runs/tiny.jsonl"
H="--ffn hybrid --lam_mode warm --lam_src gen --hid 256 --subj_hid 128 --subj label"
B="--out_boost --hid 384 --subj_hid 128"
R="--hid 384 --ffn branch"
{
for s in 0 1; do
echo "python3 subj_moe.py --ffn moe --route token --hid 384 --cl_embed lab8 $M --seed $s --tag T_moeL_s$s > runs/T_moeL_s$s.log 2>&1"
echo "python3 subj_moe.py $R $M --seed $s --tag T_brA_s$s > runs/T_brA_s$s.log 2>&1"
echo "python3 subj_moe.py $R --branch_subj 2 --doc_route lab8 $M --seed $s --tag T_brB_s$s > runs/T_brB_s$s.log 2>&1"
echo "python3 subj_moe.py $R --branch_subj 3 --doc_route lab8 $M --seed $s --tag T_brS_s$s > runs/T_brS_s$s.log 2>&1"
echo "python3 subj_moe.py $H --gen_drop 0.25 $M --seed $s --tag T_gd_s$s > runs/T_gd_s$s.log 2>&1"
echo "python3 subj_moe.py $H --subj_first 0.25 $M --seed $s --tag T_sf_s$s > runs/T_sf_s$s.log 2>&1"
echo "python3 subj_moe.py --out_subj cluster --doc_route lab8 $B $M --seed $s --tag T_ab_s$s > runs/T_ab_s$s.log 2>&1"
echo "python3 subj_moe.py --out_subj token $B $M --seed $s --tag T_abt_s$s > runs/T_abt_s$s.log 2>&1"
done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
