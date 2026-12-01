"""Wikipedia in 8 Latin-script languages as 8 'subjects' (naturally conflicting: shared word pieces, different continuations).
Reads wiki_dl/{lang}.parquet (text column only), builds one shared 4096-piece BPE tokenizer, writes
data_wiki/{lang}_{split}.npy (uint16, docs separated by EOS), and clusters/lab8_{lang}_{split}_tok.npy (language id per token)
and clusters/labrnd / pfxsh8 equivalents are not needed. Articles are truncated to 4000 characters, 500 val docs per language."""
import json, os, numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "wiki_dl"); OUT = os.path.join(HERE, "data_wiki")
os.makedirs(OUT, exist_ok=True)
LANGS = "en,fr,es,de,it,pt,nl,sv".split(","); VOCAB, CAP, NHOLD = 4096, 10_000_000, 500
rng = np.random.default_rng(0); docs = {}
for l in LANGS:
    t = pq.ParquetFile(os.path.join(RAW, l + ".parquet")); d = []
    for b in t.iter_batches(batch_size=2000, columns=["text"]):
        d += [x[:4000] for x in b.column(0).to_pylist() if x and len(x) > 500]
        if len(d) >= 40000: break
    rng.shuffle(d); docs[l] = d; print(l, len(d), "docs", flush=True)
tok = Tokenizer(models.BPE(unk_token=None)); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
tok.train_from_iterator([x for l in LANGS for x in docs[l][NHOLD:NHOLD + 3000]],
                        trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<eos>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(os.path.join(OUT, "tokenizer.json")); EOS = tok.token_to_id("<eos>"); stats = {}
for i, l in enumerate(LANGS):
    for split, ds in (("val", docs[l][:NHOLD]), ("train", docs[l][NHOLD:])):
        out, n = [], 0
        for j in range(0, len(ds), 2000):
            for e in tok.encode_batch(ds[j:j + 2000]): out.append(np.array(e.ids + [EOS], np.uint16)); n += len(e.ids) + 1
            if split == "train" and n >= CAP: break
        arr = np.concatenate(out); arr = arr[:CAP] if split == "train" else arr
        np.save(os.path.join(OUT, f"{l}_{split}.npy"), arr); stats[f"{l}_{split}"] = int(arr.size)
        np.save(os.path.join(HERE, "clusters", f"lab8_{l}_{split}_tok.npy"), np.full(arr.size, i, np.uint8))
    print(l, stats[f"{l}_train"], stats[f"{l}_val"], flush=True)
json.dump({"subjects": LANGS, "eos": EOS, "vocab": VOCAB, "tokens": stats}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
# overlap: share of val tokens (by count) whose token id is also in the top-1000 of at least 4 languages
