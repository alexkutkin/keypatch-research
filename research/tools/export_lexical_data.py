#!/usr/bin/env python3
"""Build a count lexicon and protected name list from research artifacts.

No network, no private text, no fitted-model changes. Run after the research
reproduction has produced research/v4/vocab.json and unigram.npy. These counts
are derived from Tatoeba train-only sentences; source/license in data/NOTICE.md.
"""
import argparse, json, re, hashlib, sys
from pathlib import Path
import numpy as np

def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, default=root)
    parser.add_argument("--max-bigrams", type=int, default=500_000)
    parser.add_argument("--output", type=Path, default=root / "data")
    args = parser.parse_args()
    args.research = args.research.resolve()
    data = args.research / "v4"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((data / "vocab.json").read_text(encoding="utf-8"))
    counts = np.load(data / "unigram.npy", allow_pickle=False)
    if len(vocab) != len(counts) or set(vocab.values()) != set(range(len(counts))):
        raise SystemExit("Invalid vocabulary/count alignment")
    rows = sorted(
        (word, int(counts[i]))
        for word, i in vocab.items()
        if word == word.lower() and re.fullmatch(r"[a-zа-яё]+", word) and counts[i] > 0
    )
    sys.path.insert(0, str(args.research))
    from bench import TRAIN_NAMES
    terms = {w.lower() for w in TRAIN_NAMES}
    for values in json.loads((data / "npm_packages.json").read_text(encoding="utf-8")).values():
        if isinstance(values, list):
            terms.update(x[0].lower().split("/")[-1] for x in values)
    terms.update(json.loads((data / "github_topics.json").read_text(encoding="utf-8")))
    terms = sorted(w for w in terms if len(w) >= 3 and re.fullmatch(r"[a-zа-яё0-9._+-]+",w))
    files = {"lexicon.tsv": "".join(f"{word}\t{count}\n" for word,count in rows),
             "terms.txt": "".join(f"{word}\n" for word in terms)}
    # Top non-singleton train-only bigrams, deterministic ties by packed key.
    bi_keys=np.load(data / "bigram_keys.npy", allow_pickle=False)
    bi_vals=np.load(data / "bigram_vals.npy", allow_pickle=False)
    if len(bi_keys)!=len(bi_vals): raise SystemExit("Invalid bigram arrays")
    if args.max_bigrams<0: raise SystemExit("--max-bigrams must be nonnegative")
    ids=np.flatnonzero(bi_vals>=2)
    order=np.lexsort((bi_keys[ids],-bi_vals[ids].astype(np.int64)))
    chosen=ids[order[:args.max_bigrams]]
    chosen=chosen[np.argsort(bi_keys[chosen])]
    words=[None]*len(vocab)
    for word,i in vocab.items(): words[i]=word
    mask=(1<<21)-1
    def allowed(word):
        return word in ("<s>","</s>") or bool(re.fullmatch(r"[a-zа-яё]+",word))
    bigrams=[]
    for ix in chosen:
        key=int(bi_keys[ix]); left=words[key>>21]; right=words[key&mask]
        if allowed(left) and allowed(right): bigrams.append(f"{left}\t{right}\t{int(bi_vals[ix])}\n")
    files["bigrams.tsv"]="".join(bigrams)
    for name, content in files.items():
        path = out / name
        path.write_bytes(content.encode("utf-8"))
        print(name, len(content.splitlines()), hashlib.sha256(path.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
