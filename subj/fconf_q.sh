#!/bin/zsh
# Why the conflict win disappears at full size (summary.md, Phase 14 follow-up, 12-01). Full size as full_q.sh (4 layers, d256,
# 32 experts, 9,000 steps; seed 0 gave flat 3.735, mixed 16 shared + 2 private per subject 3.733).
# (A) seed-1 repeat at CONFLICT=2000: is the tie real?
# (B) maximum conflict (every token id from 300 up, 3,796 ids), seed 0: if the win needs conflict that is large relative to the
#     model's room, it comes back here; if the bigger model absorbs conflict whatever its amount, it stays a tie.
# Checkpoints saved; per-token losses split into conflicted and other targets (fconf_an.py).
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/fconf_done
caffeinate -i -w $$ &
B="--layers 4 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8 --steps 9000 --out runs/conf.jsonl"
M="--route group --n_clusters 8"
pair() {  # $1 conflict ids, $2 seed, $3 name
  CONFLICT=$1 python3 subj_moe.py ${=B} --seed $2 --save ckpt/FX32_flat_$3.pt --tag FX32_flat_$3 > runs/FX32_flat_$3.log 2>&1 &
  local p1=$!
  CONFLICT=$1 GSHARE=16 python3 subj_moe.py ${=B} ${=M} --seed $2 --save ckpt/FX32_mixed_$3.pt --tag FX32_mixed_$3 > runs/FX32_mixed_$3.log 2>&1 &
  local p2=$!
  wait $p1 $p2
}
pair 2000 1 c2000_s1
pair 3796 0 c3796_s0
C="--layers 4 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
for t n in c2000_s1 2000 c3796_s0 3796; do
  CONFLICT=$n python3 subj_moe.py ${=C} --load ckpt/FX32_flat_$t.pt --tokloss_out tokloss/fx32_flat_$t.npz >> runs/_tl_fx.log 2>&1
  CONFLICT=$n GSHARE=16 python3 subj_moe.py ${=C} ${=M} --load ckpt/FX32_mixed_$t.pt --tokloss_out tokloss/fx32_mixed_$t.npz >> runs/_tl_fx.log 2>&1
done
python3 fconf_an.py > runs/fconf_an.log 2>&1
touch runs/fconf_done
