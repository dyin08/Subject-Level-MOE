#!/bin/zsh
# plan8_q.sh, queued 12-07 15:50. Stage 1 of plan.md: which part of a trained-out per-token MoE should be subject-level?
# Start: the 90,000-step generalists, seed 0 (MoE 8 3.559, MoE 88 3.413; CAP_m8gen_1e-3, CAP_m88gen_1e-3). One part is trained per
# subject for 2,500 own-subject steps (8 subjects = 20,000 steps per arm; all other weights frozen and shared, lr 1e-3 only), against
# the same generalist given 20,000 more mixed steps (lr 1e-3 and 3e-4, judged at its better one). Equal: total steps (110,000),
# arithmetic per token, information (both told the subject). Loaded weights per subject are unchanged. Stored weights added per
# subject: attn 0.13M, emb (word table) 0.52M, trunk (everything outside the experts) 0.71M, ffn (experts, MoE 8 only) 1.57M,
# full copy (MoE 8 only) 2.28M. Phase 19 ran this from a 10,000-step model, where the frozen shared weights missed 3,000 steps worth
# 0.06 to the rival; from a trained-out generalist the rival's extra steps are worth little, so the parts are compared fairly.
# Written before running (gain over the generalist with the same extra steps):
#   MoE 8:  full +0.08..+0.14 (bet +0.10); trunk +0.05..+0.10 (bet +0.07); emb +0.04..+0.09 (bet +0.06); ffn +0.02..+0.06 (bet +0.04);
#           attn 0..+0.03 (bet +0.02). Order trunk > emb > ffn > attn.
#   MoE 88: trunk +0.02..+0.06 (bet +0.04); emb +0.02..+0.05 (bet +0.03); attn under +0.02.
# Falsifier: MoE 8 trunk below +0.03 -> the subject gain needs private experts; the equal-disk claim (plan.md, claim B) is dropped.
# Gate for stage 2B: MoE 88 trunk or emb at +0.03 or more on at least 7 of 8 subjects.
# Chain A (MoE 8) starts at once; chain B (MoE 88) after plan 7, so at most four runs share the GPU.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.12 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.1 EVAL_BS=8
rm -f runs/plan8_done
until pmset -g batt | grep -q "AC Power" && ! pgrep -f bench_time.py > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
echo "plan8 started $(date)" > runs/plan8_q.log
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --seed 0 --out runs/plan8.jsonl"
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
gen() {  # base (m8 | m88), experts, lr: the generalist, +20,000 mixed steps
  python3 subj_moe.py ${=B} --experts $2 --init ckpt/CAP_${1}gen_1e-3.pt --lr $3 --steps 20000 --spliced_frac 0 --save ckpt/P8_${1}_gen_$3.pt --tag P8_${1}_gen_$3 > runs/P8_${1}_gen_$3.log 2>&1
  python3 subj_moe.py ${=C} --experts $2 --load ckpt/P8_${1}_gen_$3.pt --tokloss_out tokloss/p8_${1}_gen_$3.npz >> runs/plan8_q.log 2>&1
}
part() {  # base, experts, part (attn | emb | trunk | ffn | full): 8 subjects, 2,500 own-subject steps each, only that part trained
  for s in 0 1 2 3 4 5 6 7; do
    if [ $3 = full ]; then unset TRAINONLY; else export TRAINONLY=$3; fi
    python3 subj_moe.py ${=B} --experts $2 --init ckpt/CAP_${1}gen_1e-3.pt --lr 1e-3 --steps 2500 --train_subj $s --save ckpt/P8_${1}_$3$s.pt --tag P8_${1}_$3$s > runs/P8_${1}_$3$s.log 2>&1
    unset TRAINONLY
    python3 subj_moe.py ${=C} --experts $2 --load ckpt/P8_${1}_$3$s.pt --tokloss_out tokloss/p8_${1}_$3$s.npz >> runs/plan8_q.log 2>&1
    if [ $1 = m88 ]; then rm -f ckpt/P8_${1}_$3$s.pt; fi   # 72 MB each; reproducible from the command above
  done
}
( gen m8 8 1e-3; part m8 8 trunk; part m8 8 emb; gen m8 8 3e-4; part m8 8 ffn; part m8 8 attn; part m8 8 full ) &
( while pgrep -f plan7_q.sh > /dev/null && [ ! -f runs/plan7_done ]; do sleep 120; done
  gen m88 88 1e-3; part m88 88 trunk; part m88 88 emb; gen m88 88 3e-4; part m88 88 attn ) &
wait
python3 plan8_an.py > runs/plan8_an.log 2>&1
touch runs/plan8_done
