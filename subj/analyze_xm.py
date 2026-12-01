"""Exposure-matched expert test (runs/xm.jsonl): does removing an expert hurt its own subject more than others,
once own- and other-subject tokens are matched on exposure? Values are x1000 nats, mean over (layer, expert) cells.
  ordinary : damage on all own-subject tokens minus all other tokens (the original removal-style test)
  routed   : same, only tokens that actually reached the expert
  matched  : routed tokens, compared within bins of gate, gate margin, baseline loss and position
"""
import json, collections, numpy as np
rows = [json.loads(l) for l in open("runs/xm.jsonl")]
by = collections.defaultdict(list)
for r in rows: by[r["tag"].rsplit("_s", 1)[0]].append(r)
ORDER = [("Learned per-token router", ["token", "edl_subj", "edl_minidoc8", "edl_minircdoc8", "edl_hid8", "edl_km8", "edl_hidrc8",
                                       "edl_rc8", "edl_rand8", "edl_km8_b05", "edl_rand8_b05"]),
         ("Learned chunk router", ["chunk64", "ch_edl_km8", "ch_edl_rand8"]),
         ("Fixed routing", ["label", "cl_hid_prev", "cl_km_prev", "randchunk"]),
         ("Document cluster = subject (every token -> its document's cluster expert)", ["doc_mini8", "doc_minirc8", "doc_minish8"]),
         ("Hybrid: per-token general expert + lambda x subject expert (tests probe the subject bank)",
          ["hyb_cl", "hyb_km", "hyb_hidrc", "hyb_randchunk", "hyb_tok", "hyb_label", "hyb_doc", "hyb_docsh"])]
print(__doc__)
for g, tags in ORDER:
    print(f"== {g}\n  {'run':16s} {'n':>2s} {'loss':>6s} {'NMI':>5s} {'share':>5s} {'ordinary':>14s} {'routed':>14s} {'matched':>14s} {'m>0':>4s} {'cov':>4s}")
    for t in tags:
        rs = by.get(t)
        if not rs: continue
        m = lambda k: np.mean([r[k] for r in rs])
        se = lambda k: np.sqrt(np.mean([r[k + "_se"] ** 2 for r in rs]) / len(rs))
        f = lambda k: f"{1000 * m(k):+6.1f} ±{1000 * se(k):4.1f}  "
        print(f"  {t:16s} {len(rs):2d} {m('loss_nat'):6.3f} {m('L3_nmi'):5.2f} {m('share'):5.2f} {f('ordinary')}{f('routed')}{f('matched')}"
              f"{m('matched_pos'):4.2f} {m('coverage'):4.2f}")
print("\nshare = fraction of an expert's tokens from its own subject (1/8 = 0.125 is no preference); m>0 = fraction of cells with")
print("matched > 0; cov = fraction of own-subject routed tokens that found an exposure match; ± = standard error over cells.")
