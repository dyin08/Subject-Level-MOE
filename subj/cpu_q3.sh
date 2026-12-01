#!/bin/zsh
# Tiny CPU tests at 10000 steps (~20M tokens): at 3000 steps dense (4.724) beat the 8-expert MoE (4.746), so the model
# was not capacity-limited and every expert method was handicapped. Seed 0 first; references first.
export DEV=cpu OMP_NUM_THREADS=2
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --out runs/tiny10k.jsonl"
H="--ffn hybrid --lam_mode warm --lam_src gen --hid 256 --subj_hid 128 --subj label"
B="--out_boost --hid 384 --subj_hid 128"
R="--hid 384 --ffn branch"
{
for s in 0; do
echo "python3 subj_moe.py --ffn moe --route token --hid 384 $M --seed $s --tag K_moe_s$s > runs/K_moe_s$s.log 2>&1"
echo "python3 subj_moe.py --ffn dense --hid 384 $M --seed $s --tag K_dn_s$s > runs/K_dn_s$s.log 2>&1"
echo "python3 subj_moe.py --ffn moe --route token --hid 384 --cl_embed lab8 $M --seed $s --tag K_moeL_s$s > runs/K_moeL_s$s.log 2>&1"
echo "python3 subj_moe.py $R $M --seed $s --tag K_brA_s$s > runs/K_brA_s$s.log 2>&1"
echo "python3 subj_moe.py $R --branch_subj 2 --doc_route lab8 $M --seed $s --tag K_brB_s$s > runs/K_brB_s$s.log 2>&1"
echo "python3 subj_moe.py $R --branch_subj 3 --doc_route lab8 $M --seed $s --tag K_brS_s$s > runs/K_brS_s$s.log 2>&1"
echo "python3 subj_moe.py $H --gen_drop 0.25 $M --seed $s --tag K_gd_s$s > runs/K_gd_s$s.log 2>&1"
echo "python3 subj_moe.py $H --subj_first 0.25 $M --seed $s --tag K_sf_s$s > runs/K_sf_s$s.log 2>&1"
echo "python3 subj_moe.py --out_subj cluster --doc_route lab8 $B $M --seed $s --tag K_ab_s$s > runs/K_ab_s$s.log 2>&1"
echo "python3 subj_moe.py --out_subj token $B $M --seed $s --tag K_abt_s$s > runs/K_abt_s$s.log 2>&1"
echo "python3 subj_moe.py $H $M --seed $s --tag K_orc_s$s > runs/K_orc_s$s.log 2>&1"
done
} | xargs -P 4 -S 4096 -I{} zsh -c '{}'
