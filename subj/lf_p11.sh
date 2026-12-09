#!/bin/zsh
# Full-width blend (plan.md, registered 12-09 18:20): label-free scoring of plan 11's copies and better generalist, forward passes only.
# Copy k is fed its own label k; the generalist a label guessed from the text so far. Skips outputs that exist. Then softlf_p11_an.py.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.15 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.12 EVAL_BS=8
CF="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --heads 4 --ffn moe --experts 8 --cl_embed lab8 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
[ -f tokloss/evallab_unigram_p10.npy ] || python3 mk_evallab_p10.py
for k in 0 1 2 3 4 5 6 7; do
  [ -f tokloss/lf_p11_full${k}.npz ] || EVALLAB=tokloss/evallab_const${k}_p10.npy python3 subj_moe.py ${=CF} --load ckpt/P11_full${k}.pt --tokloss_out tokloss/lf_p11_full${k}.npz
done
[ -f tokloss/lf_p11_gen.npz ] || EVALLAB=tokloss/evallab_unigram_p10.npy python3 subj_moe.py ${=CF} --load ckpt/P11_gen_3e-4.pt --tokloss_out tokloss/lf_p11_gen.npz
