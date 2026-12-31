# Native candidate-lattice follow-up (2026-12-31)

Native v1 was a compact baseline with a linear ranker and per-span candidates. The experiment reuses its train-only
word/bigram data and actual native CLI candidate features, adds whole-chunk
physical-layout alternatives (including ambiguous edge punctuation and
single-letter words), neighboring candidate anchors, and fits a 38-feature
histogram gradient-boosted classifier. No large language model, cloud
inference, unconstrained text generation, or user text is used.

## Diagnosis

On the exact original Russian synthetic validation partition (not final),
the compiled v1 fixes 616/808 (76.24%). An oracle picking any existing
correct native candidate fixes 632/808 (78.22%). For consecutive wrong-layout
runs, both achieve 173/243. The oracle result identifies candidate generation as a larger limit than classification. Of 176 missing exact fixes, a diagnostic heuristic
attributes 85 to layout punctuation at word edges, 52 to one-letter words,
5 to missing lexical entries and 34 to other mapping/guard/span failures.
The diagnostic groups include no raw corpus text; these are approximate
reason buckets, not independently instrumented causal traces.

A development-only grid using the exact 20 native features raises mixed
synthetic recall from 1371/1631 to at most 1388/1631 (best selected configuration
also uses one-hop neighbor features). There is little headroom without
expanding the candidate lattice.

## New model and held-out test

Train with the original frozen train records; split validation by normalized
gold hash (paired clean/dirty records stay in one half), select the algorithm
and thresholds on calibration half, inspect the other half. Note that the
overall candidate design was informed by prior validation diagnostics.
The 38-feature selected model used 150 trees, max 31 leaves, learning rate
0.08, L2 regularization 1, positive weight 1, decision threshold 1.75, gap 0.
On the validation check half, exact Russian error recall goes from 304/397
to 386/397, with 386/387 edit precision and zero changed Russian clean
controls (270 selections).

Freeze the model before a fresh test. The new draw uses the untouched
previously unused sentences from Tatoeba **test hash partition**, excludes 45,257 previously selected IDs
and 43,180 matching normalized corpus text hashes, and uses the existing
five-stratum corruption generator. 899 Russian and 900 English dirty
selections are paired with clean controls. No parameter tuning took place
on this fresh test.

| Fresh synthetic test | Native v1 | New Python prototype |
|---|---:|---:|
| RU corrected chunks | 1038/1331 (77.99%) | **1285/1331 (96.54%)** |
| RU correct edits / edits | 1038/1090 (95.23%) | **1285/1289 (99.69%)** |
| RU clean changed | 2/899 | 1/899 |
| EN corrected chunks | 1179/1315 (89.66%) | 1255/1315 (95.44%) |
| EN correct edits / edits | 1179/1186 (99.41%) | 1255/1257 (99.84%) |
| EN clean changed | 1/900 | 1/900 |

Russian wrong-layout runs improve 299/424 → 408/424, isolated layout
133/177 → 171/177. Oracle new RU candidates: 1315/1331 (98.80%).
These are synthetic physical errors, not real-world document accuracy.

## Observed transpositions

On the original four annotated Russian transposition subsets, the same
frozen model repairs **167/198 (84.34%)** versus v1 164/198 (82.83%).
Precision changes from 164/174 (94.25%) to 167/178 (93.82%); both modify
3/198 clean selections. The original, richer V4 reference still wins
on these real observed errors (185/198). The improvement is larger on synthetic layout errors than on observed swaps. Technical validation changed 2/107 clean selections (native baseline 0/107).

## Portable model

The omitted numeric tree export (`trees-model.tsv`) contains 150 trees, 9,150 nodes,
349,306 bytes, SHA-256 `e36166b874147cae97d07a7c1e3ba10de311a6257834b2b0151c5e7947ed8e95`.
An independent numeric interpreter reproduced 500 sklearn decision logits
exactly (maximum absolute error 0), including NaN routing. The numeric export records the decision model but requires the same candidate generator and 38 features. The pickle is not included.

## Reproduction

Run original research `reproduce.sh --frozen` to reconstruct exact corpus
inputs (including syn_train, syn_val, old_nat_train/val, mobile_train/val,
tech_val). The original baseline was commit f2013377 of the private development repository. Its executable, data and training tooling are excluded from this public snapshot. The commands below document the historical workflow; they are not executable without those inputs. Later guard changes altered candidate eligibility.

Set paths to the reconstructed research root, original native directory
(`windows`), original executable, a new empty writable experiment
directory, and the original tooling directory in PYTHONPATH. Python 3.12.16,
scikit-learn 1.8.0, NumPy 2.3.5 were used for training; corpus scripts used
the historical pinned research dependencies. Freeze original model and
execute the final tests once after calibration. The numeric export is
provided to support independent reproduction of scores. The original
locally trained pickle was not distributed and should never be loaded from
an untrusted source.

```sh
export KEYPATCH_RESEARCH_DIR=/path/to/reconstructed/research
export KEYPATCH_NATIVE_DIR=/path/to/original/windows
export KEYPATCH_BASELINE_CLI="$KEYPATCH_NATIVE_DIR/keypatch-cli"
export KEYPATCH_EXPERIMENT_DIR=/path/to/new/experiment-directory
export PYTHONPATH="/path/to/original/tools:$KEYPATCH_RESEARCH_DIR:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$KEYPATCH_EXPERIMENT_DIR"
python rank_experiment.py --research "$KEYPATCH_RESEARCH_DIR" \
  --native "$KEYPATCH_BASELINE_CLI" --lexicon "$KEYPATCH_NATIVE_DIR/data/lexicon.tsv" \
  --output "$KEYPATCH_EXPERIMENT_DIR/rank-results.json"
python diagnose.py
python chunk_experiment.py
python export_trees.py "$KEYPATCH_EXPERIMENT_DIR/experimental_model.pkl" \
  "$KEYPATCH_EXPERIMENT_DIR/trees-model.tsv"
python fresh_eval.py
python natural_eval.py
```

The aggregate JSONs and frozen fresh IDs report the actual original run.
The portable script was re-run with the same cache and versions: model pickle and development metrics matched byte-for-byte. Reproduction may exhibit numerical differences with different dependency
versions. Raw corpus text, feature caches, and pickle are not distributed.

Additional direct prior art: [Barnes et al., EMNLP 2014](https://aclanthology.org/D14-1068/)
demonstrates character-level features and sequence labels for keyboard layout
errors in RU/EN queries; [Zhang et al., EMNLP 2018](https://aclanthology.org/D18-1030/)
uses globally constrained decoding for code-mixed language identification.
These studies use different datasets and their results are not directly
comparable. For a separate morphology/guard release study and ruspell
comparison, see [V4 follow-up](../v4-follow-up/README.md).
