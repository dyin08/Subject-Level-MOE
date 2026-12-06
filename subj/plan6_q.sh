#!/bin/zsh
# plan6_q.sh, queued 12-06 17:50. Seed 1 of the main real-text claims, which so far rest on seed 0 alone (tiny model, real Stack Exchange):
#   (a) MoE-8 subject experts tie the per-token MoE 88 at equal storage and steps (seed 0: 3.423 vs 3.413, -0.010 +/- 0.005, 2/8);
#   (b) they beat MoE 88 carved per subject and retrained at equal resident memory (seed 0: by 0.027, 8/8; plan 5);
#   (c) they beat the MoE 8 generalist at equal steps and inference cost (seed 0: by 0.136, 8/8).
# Same recipes as seed 0 (longtrain_q.sh bases, cap2_q.sh fine-tunes, plan5_q.sh carving), every run with --seed 1. Two runs at a time.
# Written before running: (a) within +/- 0.03 (bet -0.01); (b) subject experts ahead by 0.01-0.05; (c) +0.10 to +0.17.
# Falsifiers: (a) subject experts behind MoE 88 by more than 0.03 ("level with MoE 88" withdrawn); (b) carved ahead; (c) below +0.08.
# Gate: starts only on mains power, and never while the idle-machine timing benchmark (bench_time.py) is running.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.2 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.16 EVAL_BS=8 UNPAD=3
rm -f runs/plan6_done
until pmset -g batt | grep -q "AC Power" && ! pgrep -f bench_time.py > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
echo "plan6 started $(date)" > runs/plan6_q.log
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --seed 1 --out runs/seed1.jsonl"
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
# 1. bases, 30,000 mixed steps (as LT_m8_30k / LT_m88_30k)
python3 subj_moe.py ${=B} --experts 8 --steps 30000 --save ckpt/LT_m8_30k_s1.pt --tag LT_m8_30k_s1 > runs/LT_m8_30k_s1.log 2>&1 &
python3 subj_moe.py ${=B} --experts 88 --steps 30000 --save ckpt/LT_m88_30k_s1.pt --tag LT_m88_30k_s1 > runs/LT_m88_30k_s1.log 2>&1
wait
# 2a. MoE 88 generalist, +60,000 mixed steps (as CAP_m88gen_1e-3)
( python3 subj_moe.py ${=B} --experts 88 --init ckpt/LT_m88_30k_s1.pt --lr 1e-3 --steps 60000 --spliced_frac 0 --save ckpt/CAP_m88gen_s1.pt --tag CAP_m88gen_s1 > runs/CAP_m88gen_s1.log 2>&1
  python3 subj_moe.py ${=C} --experts 88 --load ckpt/CAP_m88gen_s1.pt --tokloss_out tokloss/lib_cap_m88gen_s1.npz >> runs/plan6_q.log 2>&1 ) &
# 2b. MoE-8 subject experts (7,500 own-subject steps each), MoE 8 generalist, carved MoE 88
for s in 0 1 2 3 4 5 6 7; do
  python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k_s1.pt --lr 1e-3 --steps 7500 --train_subj $s --save ckpt/CAP_m8sub${s}_s1.pt --tag CAP_m8sub${s}_s1 > runs/CAP_m8sub${s}_s1.log 2>&1
  python3 subj_moe.py ${=C} --experts 8 --load ckpt/CAP_m8sub${s}_s1.pt --tokloss_out tokloss/lib_cap_m8sub${s}_s1.npz >> runs/plan6_q.log 2>&1
done
python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k_s1.pt --lr 1e-3 --steps 60000 --spliced_frac 0 --save ckpt/CAP_m8gen_s1.pt --tag CAP_m8gen_s1 > runs/CAP_m8gen_s1.log 2>&1
python3 subj_moe.py ${=C} --experts 8 --load ckpt/CAP_m8gen_s1.pt --tokloss_out tokloss/lib_cap_m8gen_s1.npz >> runs/plan6_q.log 2>&1
PRUNE=8 python3 subj_moe.py ${=C} --experts 88 --load ckpt/LT_m88_30k_s1.pt --tokloss_out tokloss/carve30k_k8_noft_s1.npz > runs/carve_k8_noft_s1.log 2>&1
python3 carve.py runs/carve_k8_noft_s1.log ckpt/LT_m88_30k_s1.pt ckpt/CARVE_init_s1_ >> runs/plan6_q.log 2>&1
for s in 0 1 2 3 4 5 6 7; do
  python3 subj_moe.py ${=B} --experts 8 --init ckpt/CARVE_init_s1_$s.pt --lr 1e-3 --steps 7500 --train_subj $s --save ckpt/CARVE_sub${s}_s1.pt --tag CARVE_sub${s}_s1 > runs/CARVE_sub${s}_s1.log 2>&1
  python3 subj_moe.py ${=C} --experts 8 --load ckpt/CARVE_sub${s}_s1.pt --tokloss_out tokloss/lib_carve_sub${s}_s1.npz >> runs/plan6_q.log 2>&1
done
wait
python3 seed1_an.py > runs/seed1_an.log 2>&1
touch runs/plan6_done
