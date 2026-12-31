# Keypatch: V4 follow-up, Russian correction

**The original frozen final test is unchanged.** This report describes development experiments on already-used V4 validation, split by normalized clean sentence hash, plus a new non-overlapping Russian-source sample from Tatoeba's validation hash partition. The original source SHA-256 files all matched; the V4 count LM was rebuilt with exactly 858,126 Russian and 1,499,890 English training sentences, 197,106 vocabulary entries, 2,201,527 bigrams and 5,537,565 trigrams. Both original LightGBM model and mask 10 remain frozen. No private typing data, no rewriting, no network inference.

## 1. Morphological language model

Prior art: [Sorokin, BSNLP 2017](https://aclanthology.org/W17-1408.pdf) estimates morphological and lexical evidence on full Russian sentences. The paper's own F1 increased from 82.87 to 84.24 and sentence exactness from 76.99 to 78.34 with a morphological model; those results are on different data and do not transfer directly.

Experiment: map V4 train-only word bigrams to the most probable pymorphy3 POS/case/number/gender tags, lexicalizing prepositions. Aggregate 4,060,191 observed Russian adjacent pairs into 257 tags. Compute smoothed, clipped bidirectional association scores, add a candidate's neighbor-tag score to the frozen LightGBM logit at a predeclared interpolation weight {0, 0.25, 0.5, 1, 2}. Reapply unchanged V4 acceptance and technical guard. Select on split 0 only, requiring no increase in wrong edits or clean changes on all validation groups, no natural correct-edit loss; maximize synthetic recall; audit split 1 only after selection.

First pure-Cyrillic pilot: calibration 45/47 corrections for every weight; audit 44/44 at weight 0 or 1. Then identify actual Russian original source IDs (text-based language filtering was too narrow because V4 deliberately adds technical EN prefixes/suffixes). Evaluate the previously unexamined mixed Russian subset: calibration baseline 354/369; weights ≤1 identical, weight2 353/369. Audit 334/348 baseline, 335/348 predeclared weight1. But weight1 increased clean technical selection damage from 3/115 to 5/115 on the shared technical audit. The chosen weight was zero in both experiments.

Scripts: `morph_validation.py`, `morph_mixed_validation.py`; frozen result JSONs with their respective names. Tag model generated from the restored train LM, not external test text. The mixed sample excludes the first pure-script cohort; the technical/natural sets are reused, not fresh independent audits.

## 2. Relaxing the abstention rule

Instead of reranking every candidate, reconsider only an edit already accepted by V4b but vetoed by the priority guard. The original guard protects genuine technical foreign words; some of the rejected cases are strongly supported Russian layout errors. Allow release only toward a known Russian dictionary word, from an English-script raw token, with a preselected high acceptance margin and contextual evidence.

The fixed grid consists of margin {4,8,12}, frequency gain {0,1.5,3}, maximum adjacent word-context log-count {0,1,3}, morphology context {-100,0,1}. Baseline/no release is included. Calibration split 0 requires no added wrong edits or changed clean selections in any calibration group and no natural recall loss. Select maximum RU synthetic recall; do not lower original V4 acceptance. Chosen thresholds: model raw logit margin ≥8, frequency gain ≥0, context ≥0, morphology ≥0. Note that word context ≥0 is effectively inactive, so the selected evidence is lexical eligibility, strong original model confidence and non-negative morphology association.

| Development split | V4 priority guard | Guard release | Clean changed |
|---|---:|---:|---:|
| Synthetic calibration | 399/416 (95.91%) | 413/416 (99.28%) | 0/275 both |
| Synthetic audit | 378/392 (96.43%) | 389/392 (99.23%) | 0/275 both |
| Natural calibration | 7/7 | 7/7 | 0/7 both |
| Natural audit | 7/7 | 7/7 | 0/7 both |
| Technical clean calibration | — | — | 2/92 both |
| Technical clean audit | — | — | 3/115 → 4/115 |

These split audit observations are not a new held-out final test: V4 was previously configured using this validation dataset. The relaxed rule changed one additional clean technical selection.

### Replication on a fresh Russian development cohort

Freeze the operating point above. Draw 1,050 new Russian Tatoeba source sentences from the validation partition, excluding all earlier corpus IDs and normalized source text. Corrupt each via the existing five-stratum generator (including its mixed technical prefix/suffix mechanism), pair with clean control; persist exact IDs. No threshold tuning on these 2,100 selections. This is new synthetic development evidence, not the original final test.

| Metric / class | V4 guard | Guard release |
|---|---:|---:|
| All wrongly typed chunks fixed | 1462/1546 (94.57%) | **1517/1546 (98.12%)** |
| Correct edits / all edits | 1462/1472 (99.32%) | 1517/1527 (99.35%) |
| Whole corrupted selection exact | 965/1050 (91.90%) | 1019/1050 (97.05%) |
| Clean selections changed | 3/1050 | 3/1050 |
| Adjacent swap | 209/210 | 209/210 |
| Single layout | 182/210 (86.67%) | **201/210 (95.71%)** |
| Independent swap+layout | 385/420 | 413/420 |
| Layout+swap in same word | 196/210 | 203/210 |
| Consecutive wrong layout | 490/496 | 491/496 |

This recovers 55 additional corrupt chunks with no additional incorrect edits on the new synthetic cohort. The technical audit contains one additional false changed selection. These data do not establish 98% recall on natural typing errors.

Scripts/results: `guard_release.py`, `guard_release_results.json`, `guard_release_fresh.py`, `guard_release_fresh_results.json`, `guard_release_fresh_ids.json`. All results from actual CPU execution.

## 3. Comparison with ruspell 0.5.7

Found [ruspell](https://github.com/DimaKorshikov/ruspeller), published December 2026. A zero-dependency Go library with C ABI, Windows Python wheel, lossless string offsets and packed bigram tables. The code is MIT, bundled model claims CC BY-SA 3.0. Its README reports 96.4% on an author-defined real layout sample; its harder independent author sample reports EN→RU 46/60 and RU→EN 1/20. These are not directly comparable to Keypatch.

Downloaded published wheel ruspell==0.5.7 (SHA256 fa368c81d757f6b0e07fde118967063b49efe2259a2d759cf85d0a5ce306c579), ran the local binary inside a read-only sandbox (no external text transfer), compared native layout-only and Safe profile with segmentation disabled on our exact new development cohort.

| Metric | FixLayout | Safe, segmentation off |
|---|---:|---:|
| All corrupted chunks fixed | 713/1546 (46.12%) | 993/1546 (64.23%) |
| Correct edits / all edits | 713/777 (91.76%) | 993/1041 (95.39%) |
| Whole corrupted selection exactly recovered | 287/1050 | 532/1050 |
| Single layout | 140/210 | 140/210 |
| Consecutive layout | 422/496 | 421/496 |
| Clean synthetic selection changes | 0/1050 | 4/1050 |
| Clean technical validation changes | 1/207 | 6/207 |

All rows retained whitespace and chunk counts. FixLayout does not attempt swaps, so its all-class recall is naturally lower; report layout classes separately. The narrow Keypatch engine performs better for the exact synthetic physical-error scope, but the competitor's layout-only mode is more conservative on clean technical controls. Its layout-only mode is a useful conservative baseline. Reproduce with `ruspell_compare.py` against the fresh IDs file using the exact published wheel. No third-party model is redistributed.

## 4. Open questions

- **Joint sequence inference**: model intentional code switches and accidental wrong-layout runs as different hidden states, use beam/Viterbi search over the finite existing candidate lattice, learn transition costs on training only. Character-level sequence classification is established for mixed-language text ([Barnes et al.](https://aclanthology.org/D14-1068/), [Yirmibeşoğlu and Eryiğit](https://aclanthology.org/W18-6115/), [Zhang et al.](https://aclanthology.org/D18-1030/)). No unrestricted edits. Candidate oracle reached 100% on the previous synthetic final, so ranking and reject policy are the bottleneck.
- **Harder independent actual desktop evaluation**: old natural Russian sample 185/198 corrected (93.43%); approximate 95% Wilson interval 89.09–96.12%. The stricter 185/191 subset has wide interval 93.32–98.55%. The synthetic generator does not establish real error incidence; prioritize true UI typing / typo pairs with consent, manually labeled and deduplicated. [Kartaslov typo dataset](https://github.com/dkulagin/kartaslov/blob/master/dataset/orfo_and_typos/README.md) provides word-level confusion data but inferred pairs can be noisy and lack context. [RULEC-GEC](https://github.com/arozovskaya/RULEC-GEC) is authentic learner writing, not representative of native Russian typing.
- **Risk calibration at selection level**: [Learn then Test](https://arxiv.org/abs/2110.01052) supports finite-sample safety calibration under exchangeable data. Aim for 0.1% false change on clean selections, not per-token certainty. Even zero observed clean failures needs ~2,995 independent selections for a one-sided 95% upper binomial bound of 0.1%; at 1%, ~299. Current 208 technical controls are too small for stringent claims. Include independently labeled clean mixed-language technical text and many hard cases, measure whole-selection damage separately from chunk recall.
- **Optional local personalization**: whitelist deliberate English names, never log or transmit text by default, allow explicit undo/rejection to update opt-in local word/operation counts. Keep user-specific and general evaluations separate. A real user sample must be supplied or generated with the person's approval; none was used here.

## Reproduce the follow-up
From original extracted V4 research archive, install its dependencies, download and verify all used V2/V3/V4 public source hashes (original `v4/reproduce.sh` download phase). Required extra direct dependency is scikit-learn; record version. Reconstruct without retraining LightGBM: run `python v3_data.py; python v4_data.py; python v4_lm.py; python v4_extra_data.py; python v4_tech_data.py`. The latter two reconstruct development and existing source partitions; do not evaluate final metrics. Ensure `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1`. Copy the report experiment scripts into the archive root and run `morph_validation.py`, `morph_mixed_validation.py`, `guard_release.py`, `guard_release_fresh.py` in order. The first script creates the derived morphological tag matrix. No model fit or frozen final evaluation is done. To compare external competitor, install the pinned local wheel and run `ruspell_compare.py`. Only scripts, structured aggregate metrics, and selected IDs need be preserved; no raw corpora or external weights.
