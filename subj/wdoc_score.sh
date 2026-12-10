#!/bin/zsh
# Wikipedia per document (plan.md, registered 12-10 06:32): score the first 128 validation articles per language whole (DATADIR=data_wiki
# mk_docs.py 128) with plans 9 and 12. Copy k gets constant label k; the generalist the guessed language and, for the told gain, the true one.
# Skips outputs that exist. Then softdoc_an.py p9w | p12w.
export PATH=/opt/anaconda3/bin:$PATH DATADIR=data_wiki
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.15 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.12 EVAL_BS=8
C="--subjects en,fr,es,de,it,pt,nl,sv --d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --experts 8 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
sc() {  # sc <out> <label file or ""> <args...>
  o=tokloss/$1.npz; lab=$2; shift 2; [ -f $o ] && return
  if [ -n "$lab" ]; then EVALX=tokloss/wdocs_T128.npz EVALLAB=$lab python3 subj_moe.py "$@" --tokloss_out $o
  else EVALX=tokloss/wdocs_T128.npz python3 subj_moe.py "$@" --tokloss_out $o; fi
}
[ -f tokloss/wdocs_T128.npz ] || python3 mk_docs.py 128
for p in p9w p12w; do P=${(U)p}
  for k in 0 1 2 3 4 5 6 7; do sc wdoc_${p}_sub$k tokloss/wdocconst${k}_T128.npy ${=C} --load ckpt/${P}_sub$k.pt; done
  sc wdoc_${p}_gen_guess tokloss/wdocuni_T128.npy ${=C} --load ckpt/${P}_gen.pt
  sc wdoc_${p}_gen_told "" ${=C} --load ckpt/${P}_gen.pt
done
for p in p9w p12w; do python3 softdoc_an.py $p; done > runs/wdoc_an.log 2>&1
