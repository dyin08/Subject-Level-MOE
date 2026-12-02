#!/bin/zsh
# Batch-size speed test (summary.md Phase 23, equal training time; queued 12-01). The equal-time win (MoE-8 subject experts 3.311 against
# MoE 88 3.413) rests on MoE 88 steps costing 3.31x a MoE-8 step at batch 16. At equal steps the two tie (3.423 against 3.413). This
# measures the same three step times at batch 16, 64 and 256 (same models and flags as eqt_q.sh, steps 500 -> 999 of 1,000), so we know
# how much of the lead survives at larger batches. No models are kept. Runs after fconf_q.sh, so the machine is idle.
# Written before running: ratio about 2-2.5 at batch 64 and 1.3-1.8 at batch 256, i.e. an equal-time lead of roughly +0.06-0.08 and
# +0.02-0.05 (spd_an.py interpolates between the two measured expert results).
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/spd_done
while pgrep -f "fconf_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
B="--d 128 --layers 2 --heads 4 --T 128 --cl_embed lab8 --hid 384 --ffn moe --seed 0 --lr 1e-3 --steps 1000 --out runs/_test.jsonl"
: > runs/spd_power.log
for bs in 16 64 256; do
  pmset -g batt | tail -1 | sed "s/^/bs $bs start: /" >> runs/spd_power.log
  python3 subj_moe.py ${=B} --bs $bs --experts 88 --init ckpt/LT_m88_30k.pt --spliced_frac 0 --tag _spd88_b$bs > runs/SPD_88_b$bs.log 2>&1
  python3 subj_moe.py ${=B} --bs $bs --experts 8 --init ckpt/LT_m8_30k.pt --spliced_frac 0 --tag _spd8_b$bs > runs/SPD_8_b$bs.log 2>&1
  python3 subj_moe.py ${=B} --bs $bs --experts 8 --init ckpt/LT_m8_30k.pt --train_subj 0 --tag _spd8s_b$bs > runs/SPD_8s_b$bs.log 2>&1
done
python3 spd_an.py > runs/spd_an.log 2>&1
touch runs/spd_done
