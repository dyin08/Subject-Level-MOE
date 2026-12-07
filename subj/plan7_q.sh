#!/bin/zsh
# plan7_q.sh, queued 12-07 15:50. Does the subject-level step add accuracy on top of the strongest per-token MoE, at no extra inference time?
# MoE-8 subject experts beat the MoE 8 generalist by 0.136 (8 of 8) at equal steps, arithmetic per token and resident memory, but only tie
# MoE 88 (-0.010), which does the same arithmetic per token (top-1, equal expert width) and runs at 1.00-1.07x the time with fixed-capacity
# dispatch. Here the subject step is applied to MoE 88 itself: 8 MoE-88 subject experts, 7,500 own-subject steps each from the 30,000-step
# MoE 88 (lr 1e-3, the MoE-8 experts' recipe), against the MoE 88 generalist given the same 60,000 steps (CAP_m88gen).
# Equal: steps (90,000), arithmetic per token, resident memory (one subject's MoE 88), information (both told the subject). Not equal:
# stored weights (8x). Seed 0 now; seed 1 from plan 6's MoE-88 base, against plan 6's seed-1 generalist.
# Written before running: subject experts ahead by +0.03 to +0.12 (bet +0.07), on at least 6 of 8 subjects, on both seeds.
# Basis: the subject gain shrinks as the base grows (dense 384 +0.208, MoE 8 +0.136); scaling the MoE-8 experts' gain by the same
# sub-additivity of experts and subject (0.141 / 0.213) gives about +0.09; overfitting one subject with 18M weights may cut it.
# Falsifier: seed mean below +0.02 -> the subject step does not stack on a large per-token MoE; the MoE-8 win is a small-model effect.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.15 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.12 EVAL_BS=8
rm -f runs/plan7_done
until pmset -g batt | grep -q "AC Power" && ! pgrep -f bench_time.py > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
echo "plan7 started $(date)" > runs/plan7_q.log
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
for seed in 0 1; do
  if [ $seed = 0 ]; then init=ckpt/LT_m88_30k.pt; sfx=1e-3; out=runs/cap2.jsonl
  else init=ckpt/LT_m88_30k_s1.pt; sfx=s1; out=runs/seed1.jsonl
    while pgrep -f "tag LT_m88_30k_s1" > /dev/null || [ ! -f $init ]; do sleep 60; done; fi
  B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --seed $seed --out $out"
  for s in 0 1 2 3 4 5 6 7; do
    python3 subj_moe.py ${=B} --experts 88 --init $init --lr 1e-3 --steps 7500 --train_subj $s --save ckpt/CAP_m88sub${s}_$sfx.pt --tag CAP_m88sub${s}_$sfx > runs/CAP_m88sub${s}_$sfx.log 2>&1
    python3 subj_moe.py ${=C} --experts 88 --load ckpt/CAP_m88sub${s}_$sfx.pt --tokloss_out tokloss/lib_cap_m88sub${s}_$sfx.npz >> runs/plan7_q.log 2>&1
  done
done
while [ ! -f tokloss/lib_cap_m88gen_s1.npz ]; do sleep 120; done
python3 plan7_an.py > runs/plan7_an.log 2>&1
touch runs/plan7_done
