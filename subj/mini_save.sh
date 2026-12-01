#!/bin/zsh
# Retrain MiniLM-label EDL runs with checkpoints saved (for the exposure-matched test).
C="--route token --edl 0.005 --steps 3000 --bs 24"
{
echo "python3 subj_moe.py $C --edl_labels doc:mini8 --seed 0 --tag edl_minidoc8_s0 --save ckpt/edl_minidoc8_s0.pt --out runs/rerun.jsonl > runs/edl_minidoc8_s0_rerun.log 2>&1"
echo "python3 subj_moe.py $C --edl_labels doc:minirc8 --seed 0 --tag edl_minircdoc8_s0 --save ckpt/edl_minircdoc8_s0.pt --out runs/rerun.jsonl > runs/edl_minircdoc8_s0_rerun.log 2>&1"
echo "python3 subj_moe.py $C --edl_labels doc:minirc8 --seed 1 --tag edl_minircdoc8_s1 --save ckpt/edl_minircdoc8_s1.pt --out runs/edl.jsonl > runs/edl_minircdoc8_s1.log 2>&1"
} | xargs -P 3 -I{} zsh -c '{}'
