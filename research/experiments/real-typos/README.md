# Real Russian typo audit (31 December 2026)

This audit measures the original compact native baseline (private development commit 71cd814a) on a broader set of observed Russian errors. Earlier benchmarks focused on swaps and layout changes.

## Main benchmark

Source: [AI Forever SAGE spellcheck punctuation benchmark](https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark), revision `efa1663eade2afd35c8569fb149f94751c3cbfc0`. We downloaded all four official test splits (8,036 nonempty records).
We split into alphabetic tokens, case-fold for spelling-only metrics, require equal
source/reference token counts, and align equal-length replacement blocks.
The unit is an observed Russian word pair at unit character-edit distance:
one missing, extra, or substituted letter, or one adjacent transposition.
This is **edit-distance classification**, not evidence that every correction was caused
by a physical keyboard error. Some are orthography or grammatical endings. We
do not count punctuation, capitalization, splits/merges or longer edits in this
denominator. All 5,207 qualifying changed pairs are retained; output token-count
mismatches are recorded as unfixed. The corpus was used in earlier experiments
in part, so this is not a pristine blind holdout. Separate real social-media test
below excludes normalized overlap with these source/reference splits.

| Observed error | Pairs | Native baseline fixed | ruspell 0.5.7 fixed |
|---|---:|---:|---:|
| Adjacent swap | 213 | 183 | 178 |
| Missing letter | 1139 | 0 | 633 |
| Extra letter | 621 | 0 | 365 |
| Substitution | 3234 | 0 | 575 |
| Total | 5207 | 183 (3.51%) | 1751 (33.63%) |

The native baseline changed 156/117,926 reference-equal Russian tokens;
ruspell changed 145/117,926. These are token-level observations, not the
percentage of texts damaged. Actual spelling precision is not simply fixed divided
by dirty-token edits because clean and other edited words must also count.
Russpell was run locally with segmentation and real-word context changes disabled.
The original candidate generator does not propose insertion, deletion or substitution. Some colloquial vocabulary is absent from its frequency dictionary.

## Independent natural social-media check

[Russian National Corpus normalization](https://huggingface.co/datasets/ruscorpora/normalization),
revision `8fc9c1665e17a8d6e0267000055aba43f19f8a48`, 1,930 token-aligned
sentence pairs (CC BY-NC-SA 4.0, research only). After normalized source/reference
overlap and pair deduplication: 1,918. Score directly aligned Russian alphabetic
tokens, excluding merge markers and other nonword tokens. Of 384 changed pairs
of the four character-edit types, native fixed 0, ruspell fixed 70;
19/11,048 and 37/11,048 originally correct tokens respectively changed.
This social-media normalization corpus includes abbreviations and deliberate
nonstandard spellings; it is not a ground truth for personal conversational style.
No natural swap examples happened to qualify in this corpus.

## Alternative engines

1. **Frequency and context ranker**: enumerate edit-distance-one candidates from
   native lexicon, Wordfreq Russian large (713,447 entries) and gold training
   vocabulary, rank with 30 features and a HistGradientBoosting classifier.
   Train on 4,422 deduplicated public training rows, calibrate on 1,115 grouped-by-
   normalized-reference dev rows, exclude normalized overlap with public test
   sources and references. Protect titlecase and known high-frequency words.
   No policy satisfied the preregistered 95% edit precision target with >=10
   successful fixes. Fallback best dev result is 14 correct / 23 changes (61%).
   Candidate generation alone did not improve precision.
   Results are aggregate only. No fitted weights are distributed.

2. **Prior art**: [ruspell](https://github.com/DimaKorshikov/ruspeller) 0.5.7
   outperforms the current engine on missed-letter classes but still misses
   conversational examples; this is not a validated replacement.

3. **Compact model**: [SAGE FRED-T5 distilled 95M](https://huggingface.co/ai-forever/sage-fredt5-distilled-95m),
   revision `ed51b4a46603931380951a3d8456685c9215864f`. On 320 reproducibly sampled
   records (80 per test split, source <=400 characters, SHA-ranked by split/index),
   171 qualifying errors; current engine fixes 7, ruspell fixes 55, raw SAGE fixes
   127, restricted SAGE fixes 84. The restricted filter applies only one-character
   changes to aligned lowercase Russian tokens, preserves all other source bytes,
   avoids some adjacent code punctuation, and does not permit free rewriting.
   Raw model changed 26/3,244 aligned clean tokens; restricted 6/3,326.
   The raw model sometimes changes token counts, so the clean-token denominator
   differs; don't interpret this as a strictly matched clean-token comparison.
   On this CPU the 320 examples took 44.7 s in batches of eight with PyTorch;
   measured peak whole experiment process RSS ~901 MiB, not a measurement of an interactive application.
   It corrected two of three manually supplied typographic errors but not the
   rare informal word; personal example text is intentionally not stored.
   No variant met the original 95% quality target.

Additional candidate for future error statistics: [Kartaslov typo dataset](https://github.com/dkulagin/kartaslov/tree/master/dataset/orfo_and_typos),
90,972 weighted pairs in L1_5+PHON CSV (excluding header). Automatically mined,
not independently manually annotated; not used in metrics. CC BY-NC-SA 4.0.

## Reproduce

The historical baseline executable was built from private development commit 71cd814a (Blood 0.0.28). The public snapshot does not include that executable or its input data; the following describes the original workflow. To repeat the native comparisons,
copy its `keypatch-cli` and extracted `data/` into a working directory
referenced by `KEYPATCH_REAL_DIR`. The lexical/model hashes are in source_hashes.txt.
Obtain datasets from the pinned public revisions and save the four test, two train,
and RNC files under `$KEYPATCH_REAL_DIR/corpora/`; names match those listed below.
Run the scripts from this directory. Dependencies: Python 3.12, numpy 2.3.5,
scikit-learn 1.8.0, wordfreq 3.1.1, ruspell 0.5.7; neural optional PyTorch 2.6.0 CPU,
transformers 4.48.3, sentencepiece 0.2.0, local pinned SAGE model files in
`$KEYPATCH_REAL_DIR/sage/` loaded with safetensors, remote code disabled.
Set OPENBLAS_NUM_THREADS=2, OMP_NUM_THREADS=4. Verify all hashes. The Python
ranker and neural pass use the same local experiment data.

```bash
export KEYPATCH_REAL_DIR=/absolute/path/to/local/work
mkdir -p "$KEYPATCH_REAL_DIR/corpora"
base=https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark/resolve/efa1663eade2afd35c8569fb149f94751c3cbfc0/data
for f in RUSpellRU/train RUSpellRU/test MultidomainGold/train MultidomainGold/test GitHubTypoCorpusRu/test MedSpellchecker/test; do
  curl -fLsS "$base/$f.json" -o "$KEYPATCH_REAL_DIR/corpora/${f/\//_}.json"
done
curl -fLsS https://huggingface.co/datasets/ruscorpora/normalization/resolve/8fc9c1665e17a8d6e0267000055aba43f19f8a48/data.json -o "$KEYPATCH_REAL_DIR/corpora/rnc-real.json"
(cd "$KEYPATCH_REAL_DIR"; sha256sum -c /absolute/path/to/this/source_hashes.txt)
python eval_real.py
python ruspell_real.py
python rnc_real.py
python learn_real.py
python sage_real.py
```

All third-party text remains local. This experiment stores only code, aggregate
metrics, hashes and integer sample indices. Check upstream licenses before any
distribution or commercial use, especially RNC and Kartaslov; Wordfreq data and
the ruspell model have separate attribution/share-alike requirements.

