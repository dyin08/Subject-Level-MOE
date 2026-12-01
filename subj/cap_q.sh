#!/bin/zsh
# Do subject experts pay off more once the general model has run out of room?
# Reasoning: experts exist in the real world because one head cannot hold everything. Our earlier subject-expert tests were on
# briefly trained models (a quarter of one pass over the text), where a generalist is still improving on everything and has no
# reason to specialise; the gain there was 0.03-0.06. Here the general model is small and well trained before the experts branch off.
# Design (tiny dense 384, label fed, seed 0): everything starts from the 30,000-step general model LT_d384_30k.pt and gets the same
# extra training, 60,000 steps in total:
#   generalist      60,000 more steps on all subjects (whole windows only, as the experts get)
#   subject experts 8 copies, 7,500 steps each on its own subject
# Same inference time, same total training, same amount of each subject's text. Two learning rates per arm so neither is handicapped;
# each arm is judged at its better one. Scored on the same 1,024 validation windows, each expert on its own subject (cap_an.py).
# Written before running: if lack of room is what limits a generalist, the experts' lead should at least double (0.08 or more);
# if it stays near 0.05, room is not the lever.
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/cap_done
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --seed 0 --init ckpt/LT_d384_30k.pt --out runs/cap.jsonl"
{
for lr in 3e-4 1e-3; do
  echo "python3 subj_moe.py ${=B} --lr $lr --steps 60000 --spliced_frac 0 --save ckpt/CAP_gen_$lr.pt --tag CAP_gen_$lr > runs/CAP_gen_$lr.log 2>&1"
done
for lr in 3e-4 1e-3; do for s in 0 1 2 3 4 5 6 7; do
  echo "python3 subj_moe.py ${=B} --lr $lr --steps 7500 --train_subj $s --save ckpt/CAP_sub${s}_$lr.pt --tag CAP_sub${s}_$lr > runs/CAP_sub${s}_$lr.log 2>&1"
done; done
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
for lr in 3e-4 1e-3; do
  python3 subj_moe.py ${=C} --load ckpt/CAP_gen_$lr.pt --tokloss_out tokloss/lib_cap_gen_$lr.npz > /dev/null 2>&1
  for s in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=C} --load ckpt/CAP_sub${s}_$lr.pt --tokloss_out tokloss/lib_cap_sub${s}_$lr.npz > /dev/null 2>&1; done
done
python3 cap_an.py > runs/cap_an.log 2>&1
touch runs/cap_done
