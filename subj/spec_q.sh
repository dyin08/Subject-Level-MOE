#!/bin/zsh
# Which data should a specialist learn from? Tiny dense 384, seeds 0 and 1, label fed. Runs after the full-size second seed.
# Each specialist = copy of the general model, 375 steps on its own subject, chosen from 512-token blocks by subject-specificity (SPECSEL).
#   all : any block (current method)        top : most subject-specific quarter      bot : least subject-specific quarter
#   res : most specific quarter, and the general model never saw it (general trained on the other three quarters)
while pgrep -f "timefull1_q.sh" > /dev/null; do sleep 60; done
export PATH=/opt/anaconda3/bin:$PATH
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --out runs/spec.jsonl"
for s in 0 1; do echo "SPECSEL=bot:0.75 python3 subj_moe.py ${=B} --seed $s --steps 10000 --save ckpt/SP_res_s$s.pt --tag SP_resbase_s$s > runs/SP_resbase_s$s.log 2>&1"; done | xargs -P 2 -S 4096 -I{} zsh -c '{}'
{
for s in 0 1; do
  echo "SPECSEL=bot:0.75 python3 subj_moe.py ${=B} --seed $s --lr 3e-4 --init ckpt/SP_res_s$s.pt --steps 3000 --tag SP_resgen_s$s > runs/SP_resgen_s$s.log 2>&1"
  for i in 0 1 2 3 4 5 6 7; do
    C="python3 subj_moe.py ${=B} --seed $s --lr 3e-4 --steps 375 --train_subj $i"
    echo "SPECSEL=top:1.0 $C --init ckpt/TQ_d384_s$s.pt --tag SP_all_s${s}_$i > runs/SP_all_s${s}_$i.log 2>&1"
    echo "SPECSEL=top:0.25 $C --init ckpt/TQ_d384_s$s.pt --tag SP_top_s${s}_$i > runs/SP_top_s${s}_$i.log 2>&1"
    echo "SPECSEL=bot:0.25 $C --init ckpt/TQ_d384_s$s.pt --tag SP_bot_s${s}_$i > runs/SP_bot_s${s}_$i.log 2>&1"
    echo "SPECSEL=top:0.25 $C --init ckpt/SP_res_s$s.pt --tag SP_res_s${s}_$i > runs/SP_res_s${s}_$i.log 2>&1"
  done
done
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
