"""32 fine-grained subjects: the 10 Stack Exchange sites already in data/ plus 22 more, all encoded with the SAME
tokenizer (data/tokenizer.json). Writes data_fine/{subject}_{train,val}.npy (uint16, docs separated by EOS; train capped
at 4M tokens per subject, 500 val docs) and clusters/lab32_{subject}_{split}_tok.npy (subject id per token)."""
import gzip, json, os, sys, numpy as np
from tokenizers import Tokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "raw"); OLD = os.path.join(HERE, "data"); OUT = os.path.join(HERE, "data_fine")
os.makedirs(OUT, exist_ok=True)
OLDS = "math,physics,biology,chemistry,cs,law,history,cooking,music,philosophy".split(",")
NEW = "academia,travel,judaism,workplace,money,ux,crypto,photo,christianity,graphicdesign,datascience,aviation,dsp,movies,puzzling,politics,space,mechanics,english,scifi,diy,worldbuilding".split(",")
CAP, NHOLD = 4_000_000, 500
tok = Tokenizer.from_file(os.path.join(OLD, "tokenizer.json")); EOS = tok.token_to_id("<eos>"); stats = {}
rng = np.random.default_rng(1)


def enc(ds, cap=None):
    out, n = [], 0
    for i in range(0, len(ds), 2000):
        for e in tok.encode_batch(ds[i:i + 2000]): out.append(np.array(e.ids + [EOS], np.uint16)); n += len(e.ids) + 1
        if cap and n >= cap: break
    arr = np.concatenate(out); return arr[:cap] if cap else arr


for i, s in enumerate(OLDS + NEW):
    if s in OLDS: tr, va = np.load(os.path.join(OLD, s + "_train.npy"))[:CAP], np.load(os.path.join(OLD, s + "_val.npy"))
    else:
        d = []
        with gzip.open(os.path.join(RAW, s + ".stackexchange.com.jsonl.gz"), "rt") as f:
            for line in f:
                q, a = json.loads(line)[:2]; d.append(q.strip() + "\n\n" + a.strip())
        rng.shuffle(d); va, tr = enc(d[:NHOLD]), enc(d[NHOLD:], CAP)
    for sp, arr in (("train", tr), ("val", va)):
        np.save(os.path.join(OUT, f"{s}_{sp}.npy"), arr); stats[f"{s}_{sp}"] = int(arr.size)
        np.save(os.path.join(HERE, "clusters", f"lab32_{s}_{sp}_tok.npy"), np.full(arr.size, i, np.uint8))
    print(i, s, stats[f"{s}_train"], stats[f"{s}_val"], flush=True)
json.dump({"subjects": OLDS + NEW, "eos": EOS, "vocab": 4096, "tokens": stats}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
