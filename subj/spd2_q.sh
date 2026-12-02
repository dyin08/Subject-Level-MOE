#!/bin/zsh
# Batch-size speed test, repeated cleanly (summary.md Phase 23, 12-01). The first try (spd_q.sh, on battery) did not reproduce its own
# reference: at batch 16 MoE 8 took 0.067 s/step against 0.033 in eqt_budget.log (on AC), and slowed down within the run, so its ratios
# are not usable. Here: on AC power only (as the reference), machine idle, each configuration twice in reversed order, fastest of the two
# kept. Validity check: the batch-16 ratio should come back near 3.31. Predictions as before: about 2-2.5 at batch 64, 1.3-1.8 at 256.
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/spd2_done
caffeinate -i -w $$ &
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
B="--d 128 --layers 2 --heads 4 --T 128 --cl_embed lab8 --hid 384 --ffn moe --seed 0 --lr 1e-3 --steps 1000 --out runs/_test.jsonl"
run() {  # $1 kind, $2 batch, $3 repeat
  case $1 in
    88) A="--experts 88 --init ckpt/LT_m88_30k.pt --spliced_frac 0";;
    8)  A="--experts 8 --init ckpt/LT_m8_30k.pt --spliced_frac 0";;
    8s) A="--experts 8 --init ckpt/LT_m8_30k.pt --train_subj 0";;
  esac
  pmset -g batt | tail -1 | sed "s/^/$1 bs $2 r$3: /" >> runs/spd2_power.log
  python3 subj_moe.py ${=B} --bs $2 ${=A} --tag _spd2_$1_b$2_r$3 > runs/SPD2_$1_b$2_r$3.log 2>&1
}
: > runs/spd2_power.log
for bs in 16 64 256; do
  for k in 88 8 8s; do run $k $bs 1; done
  for k in 8s 8 88; do run $k $bs 2; done
done
python3 spd2_an.py > runs/spd2_an.log 2>&1
touch runs/spd2_done
