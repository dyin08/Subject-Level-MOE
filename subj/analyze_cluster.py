"""Cluster-routing study: fixed cluster routing (c-BTM style) and EDL with cluster labels, against cluster quality.

Cluster quality = NMI between the clusters and the true subject on held-out 64-token windows (offline, no training).
Prints seed means (and the per-seed spread when there are 2 seeds).
"""
import json, os, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in ("phase1", "cluster", "edl"):
    p = os.path.join(HERE, "runs", f + ".jsonl")
    if os.path.exists(p): rows += [json.loads(l) for l in open(p)]
by = collections.defaultdict(list)
for r in rows: by[r["tag"].rsplit("_s", 1)[0]].append(r)

Q = {"subject": 1.0, "none": None}
for fn, pre in (("offline.json", ""), ("offline32.json", "32")):
    p = os.path.join(HERE, "clusters", fn)
    if os.path.exists(p):
        for k, v in json.load(open(p)).items(): Q[k + pre] = v["val_w64"]["nmi"]
p = os.path.join(HERE, "clusters", "offline_hid8.json")
if os.path.exists(p):
    for k, v in json.load(open(p)).items(): Q[k] = v["w64"][0]
p = os.path.join(HERE, "clusters", "offline_mini.json")
if os.path.exists(p):
    for k, v in json.load(open(p)).items(): Q[k] = v["w64"][0]
Q["random"] = 0.0

GROUPS = {
    "Fixed routing by cluster id (c-BTM style), constant per 64-token chunk": [
        ("label", "subject", "true subject (oracle)"),
        ("cl_mini_prev", "mini8", "MiniLM k-means, prev chunk"),
        ("cl_hid_prev", "hid8_L3", "hidden-state k-means, prev chunk"),
        ("cl_km_window", "kmeans", "tf-idf k-means, whole seq (non-causal)"),
        ("cl_km_prefix", "kmeans", "tf-idf k-means, prefix"),
        ("cl_km_prev", "kmeans", "tf-idf k-means, prev chunk"),
        ("cl_hidrc_prev", "hidrc8_L3", "hidden-state random centres, prev"),
        ("cl_minirc_prev", "minirc8", "MiniLM random centres, prev chunk"),
        ("cl_rc_prev", "randcent", "tf-idf random centres, prev chunk"),
        ("randchunk", "random", "random expert per chunk"),
        ("randseq", "random", "random expert per sequence"),
        ("chunk64", "none", "learned chunk router (reference)")],
    "EDL loss (learned per-token router) with labels from": [
        ("token", "none", "no EDL (baseline)"),
        ("edl_subj", "subject", "true subject"),
        ("edl_minidoc8", "mini8", "MiniLM doc k-means 8"),
        ("edl_minidoc32", "mini32", "MiniLM doc k-means 32"),
        ("edl_minircdoc8", "minirc8", "MiniLM doc random centres"),
        ("edl_hid8", "hid8_L3", "hidden-state k-means 8"),
        ("edl_km8", "kmeans", "tf-idf k-means 8"),
        ("edl_km32", "kmeans32", "tf-idf k-means 32"),
        ("edl_hidrc8", "hidrc8_L3", "hidden-state random centres"),
        ("edl_rc8", "randcent", "tf-idf random centres"),
        ("edl_rand8", "random", "random label per chunk"),
        ("edl_subj_b0005", "subject", "true subject, 0.1x weight"),
        ("edl_km8_b0005", "kmeans", "tf-idf k-means 8, 0.1x weight"),
        ("edl_rand8_b0005", "random", "random labels, 0.1x weight"),
        ("edl_km8_b05", "kmeans", "tf-idf k-means 8, 10x weight"),
        ("edl_rand8_b05", "random", "random labels, 10x weight")],
    "EDL on top of the learned chunk router": [
        ("chunk64", "none", "no EDL"),
        ("ch_edl_km8", "kmeans", "tf-idf k-means 8"),
        ("ch_edl_rand8", "random", "random labels")],
    "References": [("dense", "none", "no experts"), ("dense608", "none", "no experts, wider")],
}


def fmt(vals, w=6, p=3):
    v = [x for x in vals if isinstance(x, (int, float))]
    if not v: return " " * (w - 1) + "-"
    s = f"{np.mean(v):{w}.{p}f}"
    return s + (f"±{abs(v[0] - v[1]) / 2:.3f}" if len(v) == 2 else "      ")


for g, items in GROUPS.items():
    print(f"\n== {g}")
    print(f"  {'run':36s} {'clQ':>5s} {'n':>2s} {'loss':>12s} {'spliced':>12s} {'sub NMI L3':>12s} {'rm own':>12s} {'rm other':>12s}")
    for tag, lab, desc in items:
        rs = by.get(tag, [])
        if not rs: print(f"  {desc:36s}  (not run yet)"); continue
        q = Q.get(lab); qs = f"{q:5.2f}" if q is not None else "    -"
        print(f"  {desc:36s} {qs} {len(rs):2d} {fmt([r['loss_nat'] for r in rs])} {fmt([r['loss_spliced'] for r in rs])} "
              f"{fmt([r.get('L3_nmi') for r in rs], 6, 2)} {fmt([r.get('removal_own') for r in rs])} {fmt([r.get('removal_other') for r in rs])}")
print("\nclQ = NMI of the label source with true subject on held-out 64-token windows (1 = subjects, 0 = random).")
print("± = half the gap between the two seeds.")
