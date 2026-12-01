#!/bin/zsh
# Mid-size version of the out-of-room test (summary.md Phase 23), after cap3_q.sh. Mid dense 384 (d 192, 3 layers, T 192; 1.76M
# weights, twice the tiny model). Same training per weight as the tiny test: base 39,000 steps, then 78,000 more, split as
#   generalist: 78,000 mixed steps (lr 1e-3 and 3e-4), whole windows only
#   8 subject experts x 9,750 own-subject steps (lr 1e-3 only, a handicap on our side): full copy, feed-forward only, word table only
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/capmid_done
while pgrep -f "cap3_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
B="--d 192 --layers 3 --heads 4 --T 192 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --seed 0 --out runs/capmid.jsonl"
python3 subj_moe.py ${=B} --steps 39000 --save ckpt/CM_d384_39k.pt --tag CM_d384_39k > runs/CM_d384_39k.log 2>&1
{
for lr in 1e-3 3e-4; do
  echo "python3 subj_moe.py ${=B} --init ckpt/CM_d384_39k.pt --lr $lr --steps 78000 --spliced_frac 0 --save ckpt/CAPMID_gen_$lr.pt --tag CAPMID_gen_$lr > runs/CAPMID_gen_$lr.log 2>&1"
done
for s in 0 1 2 3 4 5 6 7; do
  echo "python3 subj_moe.py ${=B} --init ckpt/CM_d384_39k.pt --lr 1e-3 --steps 9750 --train_subj $s --save ckpt/CAPMID_sub${s}_1e-3.pt --tag CAPMID_sub${s}_1e-3 > runs/CAPMID_sub${s}_1e-3.log 2>&1"
  echo "TRAINONLY=ffn python3 subj_moe.py ${=B} --init ckpt/CM_d384_39k.pt --lr 1e-3 --steps 9750 --train_subj $s --save ckpt/CAPMID_ffn${s}_1e-3.pt --tag CAPMID_ffn${s}_1e-3 > runs/CAPMID_ffn${s}_1e-3.log 2>&1"
  echo "TRAINONLY=emb python3 subj_moe.py ${=B} --init ckpt/CM_d384_39k.pt --lr 1e-3 --steps 9750 --train_subj $s --save ckpt/CAPMID_emb${s}_1e-3.pt --tag CAPMID_emb${s}_1e-3 > runs/CAPMID_emb${s}_1e-3.log 2>&1"
done
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
C="--d 192 --layers 3 --heads 4 --T 192 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
for lr in 1e-3 3e-4; do python3 subj_moe.py ${=C} --load ckpt/CAPMID_gen_$lr.pt --tokloss_out tokloss/lib_capmid_gen_$lr.npz > /dev/null 2>&1; done
for s in 0 1 2 3 4 5 6 7; do for a in sub ffn emb; do
  python3 subj_moe.py ${=C} --load ckpt/CAPMID_${a}${s}_1e-3.pt --tokloss_out tokloss/lib_capmid_${a}${s}_1e-3.npz > /dev/null 2>&1
done; done
python3 capmid_an.py > runs/capmid_an.log 2>&1
touch runs/capmid_done
