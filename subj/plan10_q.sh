#!/bin/zsh
# plan10_q.sh, queued 12-07 16:30. Stage 3 of plan.md: does claim A survive a larger model? Full width (2 layers, d 256, context 256,
# batch 24, expert hidden 512), MoE 8, Stack Exchange, told the subject, seed 0. Starts when plans 6 and 7 are done.
# Base: 45,000 mixed steps. Then 16,000 more steps per arm: the generalist (16,000 mixed steps, lr 1e-3 and 3e-4, judged at its better
# one); full copies (2,000 own-subject steps per subject, lr 1e-3); the part with the largest MoE-8 gain in plan 8 (same steps, rest
# frozen and shared). Equal: steps (61,000), time per token, loaded weights.
# Written before running: full copies ahead by +0.04 to +0.10 (the gain law: gain shrinks as the base gets better). Falsifier: below
# +0.03 -> claim A is a tiny-model result. The part keeps the same share of the full copies' gain as on the tiny model, within 15 points.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.15 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.12 EVAL_BS=8
rm -f runs/plan10_done
while { pgrep -f plan6c_q.sh > /dev/null && [ ! -f runs/plan6_done ] } || { pgrep -f plan7_q.sh > /dev/null && [ ! -f runs/plan7_done ] }; do sleep 120; done
until pmset -g batt | grep -q "AC Power" && ! pgrep -f bench_time.py > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
echo "plan10 started $(date)" > runs/plan10_q.log
A="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --heads 4 --ffn moe --experts 8 --cl_embed lab8"
F="$A --seed 0 --out runs/plan10.jsonl"; CF="$A --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
python3 subj_moe.py ${=F} --steps 45000 --save ckpt/P10_base.pt --tag P10_base > runs/P10_base.log 2>&1
python3 subj_moe.py ${=CF} --load ckpt/P10_base.pt --tokloss_out tokloss/p10_base.npz >> runs/plan10_q.log 2>&1
until python3 plan10_gate.py > runs/plan10_gate.log 2>&1 || ! pgrep -f plan8_q.sh > /dev/null; do sleep 300; done
part=$(awk '$1 == "PART" {print $2}' runs/plan10_gate.log); [ -z "$part" ] && part=trunk
echo "part: $part" >> runs/plan10_q.log
gen() {
  python3 subj_moe.py ${=F} --init ckpt/P10_base.pt --lr $1 --steps 16000 --spliced_frac 0 --save ckpt/P10_gen_$1.pt --tag P10_gen_$1 > runs/P10_gen_$1.log 2>&1
  python3 subj_moe.py ${=CF} --load ckpt/P10_gen_$1.pt --tokloss_out tokloss/p10_gen_$1.npz >> runs/plan10_q.log 2>&1
}
subs() {  # $1 = part (full = everything trained)
  for s in 0 1 2 3 4 5 6 7; do
    if [ $1 = full ]; then unset TRAINONLY; else export TRAINONLY=$1; fi
    python3 subj_moe.py ${=F} --init ckpt/P10_base.pt --lr 1e-3 --steps 2000 --train_subj $s --save ckpt/P10_$1$s.pt --tag P10_$1$s > runs/P10_$1$s.log 2>&1
    unset TRAINONLY
    python3 subj_moe.py ${=CF} --load ckpt/P10_$1$s.pt --tokloss_out tokloss/p10_$1$s.npz >> runs/plan10_q.log 2>&1
  done
}
( gen 1e-3; subs full ) &
( gen 3e-4; subs $part ) &
wait
python3 plan10_an.py $part > runs/plan10_an.log 2>&1
touch runs/plan10_done
