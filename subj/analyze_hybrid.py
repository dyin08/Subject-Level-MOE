"""Document-cluster subjects and the hybrid general + subject model: loss and what the gate lambda does.
Everything is compute-matched to per-token routing (one 512-wide expert per token) except dense."""
import json, collections, os, numpy as np
rows = []
for f in ("phase1", "doc", "hybrid", "cluster"):
    p = os.path.join("runs", f + ".jsonl")
    if os.path.exists(p): rows += [json.loads(l) for l in open(p)]
by = collections.defaultdict(list)
for r in rows: by[r["tag"].rsplit("_s", 1)[0]].append(r)
NAMES = [("dense", "dense FFN (no experts)"), ("token", "per-token routing, 8 x 512"),
         ("--", "HYBRID, FAIR (same inference compute as per-token routing)"),
         ("hyb1_slide", "  lambda=1, subject = own-embedding sliding window"), ("hyb1_randchunk", "  lambda=1, subject = random per chunk (control)"),
         ("hyb1_tok", "  lambda=1, both banks per-token (control)"), ("hyb1_km", "  lambda=1, subject = tf-idf cluster, prev chunk"),
         ("hyb1_self", "  lambda=1, subject = own-embedding cluster, prev chunk"), ("hybf_slide", "  lambda floor, sliding window"),
         ("hybw_slide", "  warm-up (lambda=1 first 30%) then gate, sliding"), ("hybs_slide", "  gate + full gradient to subject experts, sliding"),
         ("hybw_tok", "  warm-up then gate, both banks per-token (control)"),
         ("--", "TWEAKS (fair)"),
         ("slot_slide", "  T1: subject expert as 9th router candidate"), ("delta_slide", "  T2: full MoE + cluster low-rank adjust"),
         ("delta_randchunk", "  T2 control: random-chunk clusters"),
         ("hyb_tok", "  both banks per-token (control)"), ("hyb_slide", "  subject = own-embedding cluster, sliding window"), ("hyb_self", "  subject = own-embedding cluster, prev chunk"),
         ("hyb_km", "  subject = tf-idf cluster, prev chunk"), ("hyb_randchunk", "  subject = random per chunk (control)"),
         ("--", "HYBRID, REFERENCE ONLY (extra model or oracle information)"),
         ("hyb_cl", "  subject = hidden-state cluster (2nd model)"), ("hyb_hidrc", "  subject = hidden random centres (2nd model)"),
         ("hyb_doc", "  subject = MiniLM doc cluster (oracle)"), ("hyb_docsh", "  subject = shuffled doc cluster (oracle)"),
         ("hyb_label", "  subject = true subject (oracle)"),
         ("--", "NON-HYBRID REFERENCES"),
         ("label", "  true subject -> expert (oracle)"), ("doc_mini8", "  MiniLM doc cluster -> expert (oracle)"),
         ("doc_minish8", "  shuffled doc cluster (oracle control)"), ("cl_hid_prev", "  hidden-state cluster, prev chunk (2nd model)"),
         ("chunk64", "  learned chunk router"), ("randchunk", "  random expert per chunk")]
f = lambda v: f"{np.mean(v):.3f}" + (f"±{abs(v[0] - v[1]) / 2:.3f}" if len(v) == 2 else "      ")
print(f"{'':44s} {'n':>2s} {'loss':>12s} {'spliced':>12s} {'lambda':>7s}")
for t, d in NAMES:
    if t == "--": print(d); continue
    rs = by.get(t)
    if not rs: print(f"{d:44s}  (not run yet)"); continue
    lam = [np.mean(r["lam_mean"]) for r in rs if "lam_mean" in r]
    print(f"{d:44s} {len(rs):2d} {f([r['loss_nat'] for r in rs])} {f([r['loss_spliced'] for r in rs])} "
          f"{np.mean(lam):7.2f}" if lam else f"{d:44s} {len(rs):2d} {f([r['loss_nat'] for r in rs])} {f([r['loss_spliced'] for r in rs])}")
for t in ("hyb_cl", "slot_slide"):
    rs = by.get(t)
    if not rs: continue
    r = rs[0]
    print(f"\n{t}: lambda per layer {r['lam_mean']}; by subject " + ", ".join(f"{k} {v:.2f}" for k, v in r["lam_by_subject"].items()))
    print("  lowest lambda (subject expert switched off): " + "  ".join(f"{w!r} {v:.2f}" for w, v in r["lam_low"][:15]))
    print("  highest lambda (subject expert used most):   " + "  ".join(f"{w!r} {v:.2f}" for w, v in r["lam_high"][:15]))
