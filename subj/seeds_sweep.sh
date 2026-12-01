#!/bin/zsh
# Second seeds (with checkpoints) for the exposure-matched test, then run the test on them.
C="--steps 3000 --bs 24 --seed 1"
{
echo "python3 subj_moe.py --route token --edl 0.005 --edl_labels subject $C --tag edl_subj_s1 --save ckpt/edl_subj_s1.pt --out runs/rerun.jsonl > runs/edl_subj_s1_rerun.log 2>&1"
echo "python3 subj_moe.py --route token --edl 0.005 --edl_labels doc:mini8 $C --tag edl_minidoc8_s1 --save ckpt/edl_minidoc8_s1.pt --out runs/rerun.jsonl > runs/edl_minidoc8_s1_rerun.log 2>&1"
echo "python3 subj_moe.py --route token --edl 0.05 --edl_labels random8 $C --tag edl_rand8_b05_s1 --save ckpt/edl_rand8_b05_s1.pt --out runs/edl.jsonl > runs/edl_rand8_b05_s1.log 2>&1"
echo "python3 subj_moe.py --route cluster --cl_file hid8_L3 --cl_ctx prev $C --tag cl_hid_prev_s1 --save ckpt/cl_hid_prev_s1.pt --out runs/cluster.jsonl > runs/cl_hid_prev_s1.log 2>&1"
} | xargs -P 3 -I{} zsh -c '{}'
python3 xm_all.py edl_subj_s1 edl_minidoc8_s1 edl_rand8_b05_s1 cl_hid_prev_s1 cl_km_prev_s1 randchunk_s1 >> runs/xm_all.log 2>&1
grep -h RESULT runs/edl_subj_s1_rerun.log runs/edl_minidoc8_s1_rerun.log runs/edl_rand8_b05_s1.log runs/cl_hid_prev_s1.log | cut -c1-90
