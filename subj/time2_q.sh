#!/bin/zsh
# Does subject specialisation add on top of a wider dense base? 8 copies x 375 own-subject steps from the dense-768 and dense-3072 bases.
export PATH=/opt/anaconda3/bin:$PATH
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --out runs/time.jsonl --ffn dense --seed 0 --lr 3e-4 --steps 375"
for h in 768 3072; do for i in 0 1 2 3 4 5 6 7; do
  echo "python3 subj_moe.py ${=B} --hid $h --init ckpt/TQ_d${h}_s0.pt --train_subj $i --tag TQ_branch${h}_s0_$i > runs/TQ_branch${h}_s0_$i.log 2>&1"
done; done | xargs -P 2 -S 4096 -I{} zsh -c '{}'
