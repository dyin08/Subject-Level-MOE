#!/bin/zsh
# Phase 23 follow-ups, after cap2_q.sh. (1) Wrong-pick cost: specialists trained with half their windows from all subjects (REPLAY=0.5),
# same 7,500 steps, then the label-free choice analysis (cap_lab.py). (2) Seed 1 repeat of the 0.21 result (lr 1e-3 for both arms).
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/cap3_done
while pgrep -f "cap2_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --lr 1e-3 --out runs/cap3.jsonl"
{ for s in 0 1 2 3 4 5 6 7; do
  echo "REPLAY=0.5 python3 subj_moe.py ${=B} --seed 0 --init ckpt/LT_d384_30k.pt --steps 7500 --train_subj $s --save ckpt/CAP_rp50sub${s}_1e-3.pt --tag CAP_rp50sub${s}_1e-3 > runs/CAP_rp50sub${s}_1e-3.log 2>&1"
done; } | xargs -P 2 -S 4096 -I{} zsh -c '{}'
python3 subj_moe.py ${=B} --seed 1 --steps 30000 --save ckpt/LT_d384_30k_s1.pt --tag LT_d384_30k_s1 > runs/LT_d384_30k_s1.log 2>&1
{ echo "python3 subj_moe.py ${=B} --seed 1 --init ckpt/LT_d384_30k_s1.pt --steps 60000 --spliced_frac 0 --save ckpt/CAP_s1gen_1e-3.pt --tag CAP_s1gen_1e-3 > runs/CAP_s1gen_1e-3.log 2>&1"
  for s in 0 1 2 3 4 5 6 7; do
  echo "python3 subj_moe.py ${=B} --seed 1 --init ckpt/LT_d384_30k_s1.pt --steps 7500 --train_subj $s --save ckpt/CAP_s1sub${s}_1e-3.pt --tag CAP_s1sub${s}_1e-3 > runs/CAP_s1sub${s}_1e-3.log 2>&1"
done; } | xargs -P 2 -S 4096 -I{} zsh -c '{}'
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
for s in 0 1 2 3 4 5 6 7; do
  python3 subj_moe.py ${=C} --load ckpt/CAP_rp50sub${s}_1e-3.pt --tokloss_out tokloss/lib_cap_rp50sub${s}_1e-3.npz > /dev/null 2>&1
  python3 subj_moe.py ${=C} --load ckpt/CAP_s1sub${s}_1e-3.pt --tokloss_out tokloss/lib_cap_s1sub${s}_1e-3.npz > /dev/null 2>&1
done
python3 subj_moe.py ${=C} --load ckpt/CAP_s1gen_1e-3.pt --tokloss_out tokloss/lib_cap_s1gen_1e-3.npz > /dev/null 2>&1
python3 cap_lab.py 1e-3 cap_rp50sub cap_gen_1e-3 > runs/cap3_replay.log 2>&1
python3 cap_lab.py 1e-3 cap_s1sub cap_s1gen_1e-3 > runs/cap3_seed1.log 2>&1
touch runs/cap3_done
