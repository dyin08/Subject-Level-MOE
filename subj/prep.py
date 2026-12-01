"""Build a BPE tokenizer and per-subject token files from Stack Exchange Q&A (title+body, best answer).

Outputs subj/data/{subject}_{split}.npy (uint16 token stream, docs separated by EOS) and tokenizer.json.
Splits per subject: 500 val docs, 500 test docs, rest train (capped at TRAIN_CAP tokens).
"""
import gzip, json, os, sys, numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, OUT = os.path.join(HERE, "raw"), os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
SUBJECTS = {"math": "mathoverflow.net", "physics": "physics.stackexchange.com", "biology": "biology.stackexchange.com",
            "chemistry": "chemistry.stackexchange.com", "cs": "cs.stackexchange.com", "law": "law.stackexchange.com",
            "history": "history.stackexchange.com", "cooking": "cooking.stackexchange.com",
            # held out for the add-a-subject test
            "music": "music.stackexchange.com", "philosophy": "philosophy.stackexchange.com"}
VOCAB, TRAIN_CAP, NHOLD = 4096, 12_000_000, 500


def docs(site):
    with gzip.open(os.path.join(RAW, site + ".jsonl.gz"), "rt") as f:
        for line in f:
            q, a = json.loads(line)[:2]
            yield (q.strip() + "\n\n" + a.strip())


rng = np.random.default_rng(0)
all_docs = {}
for s, site in SUBJECTS.items():
    d = list(docs(site)); rng.shuffle(d); all_docs[s] = d
    print(s, len(d), "docs", flush=True)

tok = Tokenizer(models.BPE(unk_token=None))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<eos>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
sample = [x for s in SUBJECTS for x in all_docs[s][2 * NHOLD:2 * NHOLD + 4000]]
tok.train_from_iterator(sample, trainer)
tok.save(os.path.join(OUT, "tokenizer.json"))
EOS = tok.token_to_id("<eos>")


def encode(ds, cap=None):
    out, n = [], 0
    for i in range(0, len(ds), 2000):
        for e in tok.encode_batch(ds[i:i + 2000]):
            out.append(np.array(e.ids + [EOS], np.uint16)); n += len(e.ids) + 1
        if cap and n >= cap: break
    arr = np.concatenate(out)
    return arr[:cap] if cap else arr


stats = {}
for s, d in all_docs.items():
    parts = {"val": d[:NHOLD], "test": d[NHOLD:2 * NHOLD], "train": d[2 * NHOLD:]}
    for split, ds in parts.items():
        arr = encode(ds, TRAIN_CAP if split == "train" else None)
        np.save(os.path.join(OUT, f"{s}_{split}.npy"), arr)
        stats[f"{s}_{split}"] = int(arr.size)
    print(s, {k: v for k, v in stats.items() if k.startswith(s + "_")}, flush=True)
json.dump({"subjects": list(SUBJECTS), "eos": EOS, "vocab": VOCAB, "tokens": stats},
          open(os.path.join(OUT, "meta.json"), "w"), indent=1)
