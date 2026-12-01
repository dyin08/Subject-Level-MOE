#!/bin/zsh
# NEW PLAN, tiny model on the GPU, true subject labels, 10k steps. 3 at a time.
# 1) Ceiling: MoE 8x384 trained normally (CE_base), then 3000 more steps at lr 3e-4 on ALL subjects (CE_gen) vs on ONE
#    subject (CE_math / CE_law / CE_cooking). Specialist's gain on its own subject over CE_gen = the most any subject
#    specialist could add (the whole model is dedicated to the subject).
# 2) Late subject cloning: 8 per-token experts train normally, then each is cloned into 8 copies (64 experts, one active).
#    C_subj{30,50,70}: copy = true subject, cloned at 30/50/70% of training
#    C_rand50 : copy = random id per document (structure without subjects)
#    C_learn50: copy = learned second-level token router, + true label as input (same info)
#    F64L / F64: flat 64-expert per-token MoE from scratch, with / without the label as input
#    Main arm fixed in advance: C_subj50. Seeds 1,2 for C_subj50, C_rand50, C_learn50, F64L.
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 384 --out runs/plan.jsonl"
FT="--d 128 --layers 2 --heads 4 --T 128 --steps 3000 --bs 16 --hid 384 --lr 3e-4 --ffn moe --seed 0 --init ckpt/CE_base.pt --out runs/plan.jsonl"
C="--ffn clone"
{
echo "python3 subj_moe.py $M --ffn moe --seed 0 --tag CE_base --save ckpt/CE_base.pt > runs/CE_base.log 2>&1; python3 subj_moe.py $FT --tag CE_gen > runs/CE_gen.log 2>&1; python3 subj_moe.py $FT --train_subj 0 --tag CE_math > runs/CE_math.log 2>&1; python3 subj_moe.py $FT --train_subj 5 --tag CE_law > runs/CE_law.log 2>&1; python3 subj_moe.py $FT --train_subj 7 --tag CE_cooking > runs/CE_cooking.log 2>&1"
for s in 0 1 2; do
echo "python3 subj_moe.py $M $C --clone_mode subject --clone_at 0.5 --seed $s --tag C_subj50_s$s > runs/C_subj50_s$s.log 2>&1"
echo "python3 subj_moe.py $M --ffn moe --experts 64 --cl_embed lab8 --seed $s --tag F64L_s$s > runs/F64L_s$s.log 2>&1"
echo "python3 subj_moe.py $M $C --clone_mode random --doc_route pfxsh8 --clone_at 0.5 --seed $s --tag C_rand50_s$s > runs/C_rand50_s$s.log 2>&1"
echo "python3 subj_moe.py $M $C --clone_mode learned --cl_embed lab8 --clone_at 0.5 --seed $s --tag C_learn50_s$s > runs/C_learn50_s$s.log 2>&1"
if [ $s = 0 ]; then
echo "python3 subj_moe.py $M $C --clone_mode subject --clone_at 0.3 --seed 0 --tag C_subj30_s0 > runs/C_subj30_s0.log 2>&1"
echo "python3 subj_moe.py $M $C --clone_mode subject --clone_at 0.7 --seed 0 --tag C_subj70_s0 > runs/C_subj70_s0.log 2>&1"
echo "python3 subj_moe.py $M --ffn moe --experts 64 --seed 0 --tag F64_s0 > runs/F64_s0.log 2>&1"
fi
done
for s in 1 2; do echo "python3 subj_moe.py $M --ffn moe --seed $s --tag M8_s$s > runs/M8_s$s.log 2>&1"; done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
