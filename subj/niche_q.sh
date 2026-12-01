#!/bin/zsh
# NICHE TEST. General model = CE_base (per-token MoE 8x384, 10k steps on all 8 subjects), kept FIXED.
# Follow-up module = one 384-wide expert after the general model, trained to correct the general model's prediction.
#   N_spec_{law,cooking,math}: follow-up trained ONLY on that subject (the subject-specific model), 3000 steps
#   N_generic : identical follow-up trained on ALL subjects, 3000 steps (same parameters, compute and training tokens)
#   N_bank    : 8 follow-ups, one per subject, trained on all subjects (each sees 1/8 of the tokens)
# Read-out: loss on the niche subject: general alone vs general+specialist vs general+generic.
while [ ! -f ckpt/CE_base.pt ]; do sleep 20; done; sleep 30
M="--d 128 --layers 2 --heads 4 --T 128 --steps 3000 --bs 16 --hid 384 --subj_hid 384 --seed 0 --init ckpt/CE_base.pt --freeze_base --out_boost --out runs/niche.jsonl"
{
echo "python3 subj_moe.py $M --out_subj cluster --doc_route lab8 --train_subj 5 --tag N_spec_law > runs/N_spec_law.log 2>&1"
echo "python3 subj_moe.py $M --out_subj single --tag N_generic > runs/N_generic.log 2>&1"
echo "python3 subj_moe.py $M --out_subj cluster --doc_route lab8 --train_subj 7 --tag N_spec_cooking > runs/N_spec_cooking.log 2>&1"
echo "python3 subj_moe.py $M --out_subj cluster --doc_route lab8 --train_subj 0 --tag N_spec_math > runs/N_spec_math.log 2>&1"
echo "python3 subj_moe.py $M --out_subj cluster --doc_route lab8 --tag N_bank > runs/N_bank.log 2>&1"
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
