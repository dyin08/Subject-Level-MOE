#!/bin/zsh
# plan5_q.sh, queued 12-05 23:50, runs alongside plan4_q.sh (tiny MoE-8 runs; plan4's run holds about 1.7 GB).
# Question: does the memory win survive a pruned-then-RETRAINED per-token MoE? Plan 2 (3a) cut MoE 88 to each subject's 8 most-used
# experts per layer with no retraining (6.611 against the MoE-8 subject experts' 3.423); a reviewer will ask for retraining.
# Here: carve each subject's 8 most-used experts out of the 30,000-step MoE 88 (ckpt/LT_m88_30k.pt; attention, embeddings and the
# label table kept) into an ordinary MoE-8 model, then train it 7,500 steps on its own subject at lr 1e-3: exactly the recipe of the
# MoE-8 subject experts (CAP_m8sub*, which started from the 30,000-step MoE 8). Equal resident memory, equal inference cost (same
# MoE-8 shape), equal total steps (30,000 + 8 x 7,500 = 90,000, as MoE 88's generalist). Only the starting point differs.
# Written before running: carved + retrained 3.44 (range 3.40-3.48), within 0.03 of the MoE-8 subject experts, slightly worse:
# each carved expert saw about a tenth of the tokens a MoE-8 expert saw (1/88 against 1/8 of the traffic) and a subject's top 8
# serve only part of its tokens, so it starts far behind (no-retraining score expected above 5); 7,500 steps erase most of that.
# Falsifier for the memory claim: carved beats the MoE-8 subject experts by more than 0.03 (then the best memory-limited model is a
# big per-token MoE cut per subject and retrained, still one model per subject, but our small-MoE recipe is not the reason).
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.15 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.12 EVAL_BS=8 UNPAD=3  # 12-06: 0.1 without UNPAD ran out of memory in the pruned scoring
rm -f runs/plan5_done
caffeinate -i -w $$ &
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --seed 0 --out runs/carve.jsonl"
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
PRUNE=8 python3 subj_moe.py ${=C} --experts 88 --load ckpt/LT_m88_30k.pt --tokloss_out tokloss/carve30k_k8_noft.npz > runs/carve_k8_noft.log 2>&1
python3 carve.py runs/carve_k8_noft.log > runs/carve.log 2>&1 || exit 1
for s in 0 1 2 3 4 5 6 7; do
  python3 subj_moe.py ${=B} --experts 8 --init ckpt/CARVE_init_s$s.pt --lr 1e-3 --steps 7500 --train_subj $s --save ckpt/CARVE_sub$s.pt --tag CARVE_sub$s > runs/CARVE_sub$s.log 2>&1
  python3 subj_moe.py ${=C} --experts 8 --load ckpt/CARVE_sub$s.pt --tokloss_out tokloss/lib_carve_sub${s}_1e-3.npz >> runs/carve.log 2>&1
  python3 carve_an.py > runs/carve_an.log 2>&1
done
# Code-drift check (written before running: within 0.01 of CAP_m8sub0): retrain the MoE-8 subject expert for subject 0 with today's
# code, same recipe, to confirm the CAP_m8sub* reference (trained 11-30) is comparable with the carved models trained now.
python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k.pt --lr 1e-3 --steps 7500 --train_subj 0 --save ckpt/CAPCHK_m8sub0.pt --tag CAPCHK_m8sub0 > runs/CAPCHK_m8sub0.log 2>&1
python3 subj_moe.py ${=C} --experts 8 --load ckpt/CAPCHK_m8sub0.pt --tokloss_out tokloss/capchk_m8sub0.npz >> runs/carve.log 2>&1
python3 carve_an.py > runs/carve_an.log 2>&1
touch runs/plan5_done
