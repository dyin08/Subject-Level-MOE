#!/bin/zsh
# Blend once per document (plan.md, registered 12-10 01:25): score whole validation documents (mk_docs.py) with every model the blend
# uses, forward passes only. Copy k gets constant label k; generalists get the guessed label and, for the told gain, the true one.
# Skips outputs that exist. Then softdoc_an.py.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.15 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.12 EVAL_BS=8
CF="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --heads 4 --ffn moe --experts 8 --cl_embed lab8 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
sc() {  # sc <out> <T> <label file or ""> <args...>
  o=tokloss/$1.npz; t=$2; lab=$3; shift 3; [ -f $o ] && return
  if [ -n "$lab" ]; then EVALX=tokloss/docs_T$t.npz EVALLAB=$lab python3 subj_moe.py "$@" --tokloss_out $o
  else EVALX=tokloss/docs_T$t.npz python3 subj_moe.py "$@" --tokloss_out $o; fi
}
for p in p10 p11; do P=${(U)p}
  for k in 0 1 2 3 4 5 6 7; do sc doc_${p}_full$k 256 tokloss/docconst${k}_T256.npy ${=CF} --load ckpt/${P}_full$k.pt; done
  sc doc_${p}_gen_guess 256 tokloss/docuni_T256.npy ${=CF} --load ckpt/${P}_gen_3e-4.pt
  sc doc_${p}_gen_told 256 "" ${=CF} --load ckpt/${P}_gen_3e-4.pt
done
for x in 1e-3 s1; do
  for k in 0 1 2 3 4 5 6 7; do sc doc_m8sub${k}_$x 128 tokloss/docconst${k}_T128.npy ${=C} --experts 8 --load ckpt/CAP_m8sub${k}_$x.pt; done
  sc doc_m8gen_guess_$x 128 tokloss/docuni_T128.npy ${=C} --experts 8 --load ckpt/CAP_m8gen_$x.pt
  sc doc_m8gen_told_$x 128 "" ${=C} --experts 8 --load ckpt/CAP_m8gen_$x.pt
  sc doc_m88gen_guess_$x 128 tokloss/docuni_T128.npy ${=C} --experts 88 --load ckpt/CAP_m88gen_$x.pt
  sc doc_m88gen_told_$x 128 "" ${=C} --experts 88 --load ckpt/CAP_m88gen_$x.pt
done
# MoE-88 copies (Claim A's MoE 88 row) on whole documents, told their own subject.
for x in 1e-3 s1; do
  for k in 0 1 2 3 4 5 6 7; do sc doc_m88sub${k}_$x 128 tokloss/docconst${k}_T128.npy ${=C} --experts 88 --load ckpt/CAP_m88sub${k}_$x.pt; done
done
