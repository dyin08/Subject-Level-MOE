#!/bin/zsh
# Equal training time (summary.md Phase 23, "Techniques to keep" 1): MoE-8 subject experts against the 88-expert MoE (same storage,
# 18M) when both get the same training time from scratch instead of the same steps. Runs after capmid_q.sh and upc_q.sh, so the speed
# measurement is on an idle machine. (1) 2,000 steps of each kind alone, same flags as the real runs. (2) eqt_budget.py turns the speeds
# into steps per expert. (3) 8 experts from the 30,000-step MoE 8, lr 1e-3, two at a time; score; compare (eqt_an.py).
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/eqt_done
while pgrep -f "zsh ./capmid_q.sh|zsh ./upc_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --seed 0 --lr 1e-3"
python3 subj_moe.py ${=B} --experts 88 --init ckpt/LT_m88_30k.pt --steps 2000 --spliced_frac 0 --out runs/_test.jsonl --tag _spd88 > runs/EQT_spd88.log 2>&1
python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k.pt --steps 2000 --spliced_frac 0 --out runs/_test.jsonl --tag _spd8 > runs/EQT_spd8.log 2>&1
python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k.pt --steps 2000 --train_subj 0 --out runs/_test.jsonl --tag _spd8s > runs/EQT_spd8s.log 2>&1
N=$(python3 eqt_budget.py)
{ for s in 0 1 2 3 4 5 6 7; do
  echo "python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k.pt --steps $N --train_subj $s --out runs/eqt.jsonl --save ckpt/EQT_m8sub${s}.pt --tag EQT_m8sub${s} > runs/EQT_m8sub${s}.log 2>&1"
done; } | xargs -P 2 -S 4096 -I{} zsh -c '{}'
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --experts 8 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
for s in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=C} --load ckpt/EQT_m8sub${s}.pt --tokloss_out tokloss/lib_eqt_m8sub${s}.npz > /dev/null 2>&1; done
python3 eqt_an.py > runs/eqt_an.log 2>&1
touch runs/eqt_done
