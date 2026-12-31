# Selective correction of typing errors in Russian and English

Exploratory research report, 31 December 2026.

## Abstract

We study whether a spelling corrector can repair accidental typing errors without rewriting adjacent text or normalizing the author's style. We compare rule-based candidate generation, corpus counts, learned edit ranking and contextual language models. On generated Russian and English swaps and layout errors, a guarded LightGBM model corrected 3,042 of 3,122 corrupt spans (97.44% recall, 99.61% edit precision). On observed Russian transpositions the same model corrected 185 of 198 (93.43% recall, 92.96% precision). A contextual classifier corrected 259 of 279 likely mechanical, dictionary-unknown errors (92.83% recall, 96.28% precision) on a later Russian test. On a further test of 1,066 texts, its reconstructed version reached 91.64% recall and 93.14% precision on the same error definition. A binary neural verifier added no correct edits. Under explicit typo-only annotation on GERA, the contextual classifier had 38.30% precision. The tested methods do not establish high-precision correction of accidental errors in everyday Russian writing.

## 1. Research question

Can local, selective edit classification repair typing mistakes while preserving the original wording, punctuation outside the selected edit, and intentional language choices?

The initial experiments consider adjacent character transpositions and accidental RU/EN keyboard-layout changes. The later Russian experiments also consider missing, extra and substituted letters. We exclude general rewriting, grammar correction and stylistic improvement from the intended task. When evidence is insufficient, the desired action is to leave the word unchanged.

This is an exploratory evaluation of established methods, not a new spelling-correction architecture or a claim of state-of-the-art performance.

## 2. Related work

| Work | Relevance to this study |
|---|---|
| [Brill and Moore (2000)](https://aclanthology.org/P00-1037/) | Noisy-channel spelling correction separates the likelihood of an intended word from the likelihood of its corruption. We use character edits and corpus priors rather than unrestricted generation. |
| [Sorokin (2017)](https://aclanthology.org/W17-1408/) | Russian spelling correction benefits from contextual and morphological features. This motivated count-based and morphology experiments. |
| [GECToR (Omelianchuk et al., 2020)](https://aclanthology.org/2020.bea-1.16/) | Predicts token transformations rather than generating a replacement sentence. The narrower typing task likewise favors local edits. |
| [Sorokin (2022)](https://aclanthology.org/2022.emnlp-main.785/); [EditScorer code](https://github.com/AlexeySorokin/EditScorer) | Separates edit proposals from a learned accept/reject decision. The published implementation tunes acceptance thresholds on development data. Our cross-encoder follows this principle but uses different data, candidates and models. |
| [SAGE (Martynov et al., 2024)](https://aclanthology.org/2024.findings-eacl.10/) | Studies synthetic corruption based on observed errors across languages and domains. We distinguish generated corruptions from annotated natural examples and use SAGE as a source of contextual proposals and benchmarks. |
| [GitHub Typo Corpus (Hagiwara and Mita, 2020)](https://aclanthology.org/2020.lrec-1.835/) | Provides observed source/target changes from commits. Its [documentation](https://github.com/mhagiwara/github-typo-corpus) notes that the original typo classification fields cover only three languages, not Russian. A one-letter correction is not direct evidence of a keyboard slip. |
| [GERA (Sorokin and Nasyrova, 2024)](https://github.com/ReginaNasyrova/GERA) | Native Russian school essays annotated by error category. The explicit typo category permits a stricter, narrower evaluation than general spelling-correction pairs. |

These papers inform the design. Their published metrics use different correction definitions and datasets; we do not compare their reported scores numerically with ours.

The report follows the [ACL Rolling Review guidance for responsible NLP research](https://aclrollingreview.org/responsibleNLPresearch/): state evaluation units, splits, selection criteria, data provenance, negative results, uncertainty and reproducibility limits. This report has not been submitted to or reviewed by ACL.

## 3. Data and evaluation

### Data sources

The reference count language model uses 858,126 Russian and 1,499,890 English training sentences from Tatoeba, grouped by normalized sentence hash. The synthetic final set has 2,100 corrupted selections and 2,100 clean controls, with 1,050 of each per language. The reference natural tests use transpositions extracted from four Russian annotated corpora and the Aalto mobile typing data. The observed Russian transposition test contains 198 dirty selections and 198 paired controls. The observed English isolated swap test contains 158 dirty/control pairs.

The subsequent Russian tests use the [SAGE spelling and punctuation benchmark](https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark), revision `efa1663eade2afd35c8569fb149f94751c3cbfc0`, [RNC normalization](https://huggingface.co/datasets/ruscorpora/normalization), revision `8fc9c1665e17a8d6e0267000055aba43f19f8a48`, and the [GERA corpus](https://github.com/ReginaNasyrova/GERA), commit `cfdd4339043e38b3e5ef2d00d0d28692c7dc8a67`.

| Partition | Rows | Aligned one-letter/swap targets | OOV targets | Likely mechanical OOV targets |
|---|---:|---:|---:|---:|
| V2 training | 2,030 | not summarized here | not measured here | not measured here |
| V2 development | 959 | 513 | 281 | 182 |
| V2 test | 971 | 500 | 268 | not summarized here |
| V3 test | 880 | 481 | 272 | 181 |
| V4 test | 1,033 | 668 | 423 | 279 |
| V5 test | 1,066 | 694 | 454 | 311 |
| GERA strict typo test | 1,305 | 32 | 25 | 18 |

V3 contains 30 GitHub, 100 medical, 250 MultidomainGold, 250 RUSpellRU and 250 RNC rows. V4 contains 600 MultidomainGold, 400 RUSpellRU and 33 RNC. V5 contains 800 MultidomainGold and 266 RUSpellRU. The GitHub and medical partitions were exhausted by earlier tests. The distribution therefore changes across rounds.

### Measures

At each word position, a system can keep the original word or propose a replacement. A correct edit matches the reference replacement exactly after the defined case normalization.

- Edit precision = correct accepted edits / all accepted edits.
- Broad single-edit recall = corrected eligible reference targets / all aligned Russian single-letter or transposition targets.
- OOV recall restricts the denominator to source words that the pymorphy3 morphological dictionary does not recognize.
- Likely mechanical OOV recall further restricts the denominator to missing or extra letters, adjacent swaps, and substitutions between nearby Russian keys. The key geometry and distance thresholds are in [the evaluator](experiments/contextual-typos/v4-round/metrics_v4.py).
- Clean-token damage and changed exact-clean rows measure edits to reference-equal content. Unaligned modified tokens count as wrong in V3–V5.

The original synthetic benchmark measures corrupt spans, which need not be individual words. The later benchmark uses case-folded alphabetic tokens. The alignment accepts equal-length blocks from a sequence matcher; it excludes splits, merges, punctuation, casing and longer edits from the recall denominator. GERA counts only explicit one-edit `S:TYPO` annotations, so corrections to other error categories count as wrong for that task. A reference is not evidence of the original author's intent.

### Partitioning and model selection

The contextual V1 development data used official SAGE training text. The pretrained generator likely saw some of those examples, so its near-perfect development scores are not valid independent evidence. V2 instead samples from official test splits and RNC, excludes official SAGE training strings, and groups records by normalized corrected text and deduplicates exact source/reference pairs. Distinct reference variants of an identical source were not explicitly checked across V2 folds. V3–V5 also exclude exact normalized source and reference overlaps with previous partitions and the 320-row neural audit. An earlier aggregate audit of official SAGE test splits may also have included later test rows. The later rows were excluded from fitting and threshold selection. These checks do not prove that upstream pretrained models never saw the examples or that the rows were pristine blind holdouts for the entire research program.

Grouped out-of-fold predictions on development data use the normalized corrected text as group key. Models and acceptance thresholds were chosen on development data, then frozen before evaluating each new test. For V3–V5 candidate inference uses only the source; an audit found that the earlier V2 candidate generator had skipped some unaligned words. The later evaluator counts unaligned changes as wrong rather than dropping them. Subsequent research rounds can learn from earlier failures, so their results are not independent replications of a fixed research program.

## 4. Methods

The reference model enumerates physical inverse operations: keep, adjacent swap, layout mapping, or layout mapping with a swap. A count language model supplies word and character frequencies and neighboring context. LightGBM scores 87 candidate features. Thresholds and margins determine whether to keep the original; a fixed guard protects plausible technical terms.

The contextual experiments enumerate Russian one-edit alternatives, including candidates from a dictionary, corpus counts, Wordfreq, morphology and ruspell. RuBERT-tiny2 (29.3M) masked context, noisy-channel features and SAGE FRED-T5 (95M) proposal and likelihood scores provide additional evidence. The larger variant projects proposed one-word edits from SAGE FRED-T5 1.7B. It does not apply the generated sentence.

V4 trains a small cross-encoder on 5,620 candidate pairs, including 539 positives, and compares its scores with a no-cross-encoder variant. An additional mixed synthetic/GERA training epoch did not improve the selected development policy. The frozen physical-only policy uses histogram gradient boosting, 100 iterations, 9 maximum leaves, minimum 25 samples per leaf, L2 regularization 4, learning rate 0.07, seed 2026, epoch 2 scores and acceptance threshold 0.625. The conservative policy uses standardized logistic regression (C=0.1) with epoch 0 scores and threshold 0.875. The full search and selected parameters are in [cross_fit.json](experiments/contextual-typos/v4-round/cross_fit.json).

V5 retains the reconstructed physical policy and examines its abstentions. A Qwen3.5 4B quantized binary classifier can choose only KEEP or a unique dictionary word obtained by removing an adjacent doubled consonant. The experimental policy uses confidence at least 0.7 and requires zero Wordfreq frequency for the source word. It was evaluated despite failing the development selection criterion, explicitly as a diagnostic rather than a selected improvement.

## 5. Results

### Reference experiments

| Test | Corrected targets / eligible targets | Recall | Edit precision |
|---|---:|---:|---:|
| Generated RU/EN, V4b guarded | 3,042/3,122 | 97.44% | 99.61% |
| Generated RU only | 1,503/1,578 | 95.25% | 99.47% |
| Observed RU adjacent swaps | 185/198 | 93.43% | 185/199 (92.96%) |
| Observed EN mobile isolated swaps | 133/158 | 84.18% | 133/140 (95.00%) |

The guarded model altered 2/2,100 synthetic clean controls and 3/198 Russian swap controls. Its whole-selection exact recovery on long generated texts was 64/80 (80%), despite 569/590 corrupt spans repaired (96.44%). Synthetic chunk recall does not estimate whole-document accuracy.

A broader audit of 8,036 annotated Russian records found 5,207 qualifying single-edit targets. The original compact native baseline fixed 183 (3.51%), all transpositions. Ruspell 0.5.7 fixed 1,751 (33.63%). This audit reused some earlier source material and is not a new blind test. It exposed a candidate-generation limit: a model restricted to swaps and layout mapping cannot repair other edit types.

See [reference results](docs/results.md) and [the natural error audit](experiments/real-typos/) for the full denominators and controls.

### Contextual edit selection

| Test and policy | Correct / emitted | Precision | Broad recall | OOV recall | Likely mechanical OOV recall |
|---|---:|---:|---:|---:|---:|
| V2 hybrid, 500-row subset | 101/103 | 98.06% | 101/279 | 97/140 | 74/104 |
| V3 SAGE17 + cascade | 226/245 | 92.24% | 226/481 | 226/272 | 158/181 |
| V4 conservative | 331/336 | 98.51% | 331/668 | 331/423 | 236/279 |
| V4 physical-only | 259/269 | 96.28% | 259/668 | 259/423 | 259/279 |
| V4 balanced (exploratory) | 387/414 | 93.48% | 387/668 | 387/423 | 266/279 |
| V4 SAGE95 with dictionary guard | 347/364 | 95.33% | 347/668 | 347/423 | 244/279 |
| V4 ruspell, dictionary guard | 271/338 | 80.18% | 271/668 | 271/423 | 201/279 |
| V5 physical-only, reconstructed | 285/306 | 93.14% | 285/694 | 285/454 | 285/311 |
| V5 with Qwen verifier | 285/306 | 93.14% | 285/694 | 285/454 | 285/311 |
| V5 rule-only diagnostic | 287/309 | 92.88% | 287/694 | 287/454 | 287/311 |

The V2 hybrid had only 93.10% precision on development. The V3 stronger policy had 228/240 (95%) development precision and 228/281 OOV recall, but failed the independent precision target. V4 conservative development precision was 203/211 (96.21%); physical-only development precision was 160/168 (95.24%). V5's grouped development fallback added one correct and one wrong edit to the primary model, yielding 161/170 (94.71%). The full-development fitted classifier gained no correct edits and made one wrong edit with the fallback.

On the same V4 data, the simpler SAGE95 guard recovered more broad errors than either conservative physical policy at the expense of precision relative to V4 conservative. The physical-only model recovered more likely mechanical errors than the fixed SAGE95 guard. There is no single best policy across these objectives.

V4 physical-only changed 1/97 exact-clean rows and 6/13,503 aligned clean tokens; two modified tokens were unaligned. V5 changed 2/129 exact-clean rows and 5/14,634 aligned clean tokens; seven modified tokens were unaligned. The V5 verifier made no additional changes on three eligible primary abstentions; the rule-only diagnostic made two correct and one incorrect additional change. Private regression examples and their individual artifacts are excluded from this public snapshot and are not used in the reported benchmark results.

### Explicit typo-only test

On 1,305 GERA texts, the physical-only policy corrected 18/18 likely mechanical OOV typos, or 18/32 of all explicit single-edit typos. It emitted 47 changes, giving strict precision of 18/47 (38.30%). The post-test category audit found that 28 of the 29 remaining changes match other annotated spelling errors, and one was unmatched. The audit does not change the original strict metric.

This result distinguishes grammatical or orthographic correctness from the narrower objective of correcting accidental typing. The rule based on character geometry is not sufficient to make that distinction.

### Uncertainty

| Estimate | Observed value | 95% Wilson interval |
|---|---:|---:|
| V4 physical precision | 259/269 (96.28%) | 93.29–97.97% |
| V4 physical recall | 259/279 (92.83%) | 89.19–95.31% |
| V5 physical precision | 285/306 (93.14%) | 89.74–95.47% |
| V5 physical recall | 285/311 (91.64%) | 88.03–94.23% |
| GERA strict precision | 18/47 (38.30%) | 25.79–52.57% |

These intervals assume independent edit observations. Multiple edits in a sentence and shared sources can violate this assumption. They illustrate sampling uncertainty, not cluster-aware confidence bounds. The table reports individual frozen runs; repeated-seed variability was not measured. No statistical significance claim is made for differences between V4 and V5.

## 6. Discussion and conclusion

The research supports a limited result. Rules and a learned ranker recover many synthetic swaps and layout errors without generating text. Adding context and broadening candidate generation helps on observed missing, extra and swapped letters. On one annotated benchmark, a narrowly defined policy exceeded 95% precision while correcting 92.8% of its target subset. On the next test, precision fell to 93.1%.

The results also expose a mismatch between the intended task and its observable labels. A one-character deviation can be an accidental keystroke, a misspelling or an intentional word form. The [MultidomainGold annotation instructions](https://github.com/ai-forever/sage/blob/main/docs/source/rst/datasets/MultidomainGold.rst) explicitly describe the absence of a rigorous rule for distinguishing the origin of such deviations. GERA demonstrates the practical consequence: correcting a different annotated spelling error is a false positive when the target is unintentional typing errors alone.

Further improvement cannot be established by changing the model or threshold against the same broad spelling labels. A more direct evaluation requires independently annotated typing errors in natural Russian conversation, with unchanged slang, proper names, mixed-language technical terms and known valid words as controls. The model's inability to correct known-word errors and its restriction to unit edits are separate limitations.

The original 96–97% quality goal for real-world typing is not established. We stop at the experimental findings rather than present an application as validated.

## 7. Limitations, data rights and reproducibility

- The natural benchmarks are not representative samples of one user's typing. We have no representative observed wrong-layout corpus, and the GERA texts are school essays rather than developer chat.
- Upstream pretraining overlap remains unknown. V1's training overlap and V2's alignment difference are documented above. V5 reconstructed checkpoints for the cross-encoder matched byte-for-byte, but its fitted HGB policy tuple did not match the V4 hash. Grouped development results matched; exact identity of the complete policy remains unverified.
- The experiments ran on Linux CPU. Reference timings and per-run details are in the individual reports. Total compute across all exploratory runs was not recorded. No throughput or memory claim for a finished correction tool follows from these experiments.
- The source corpora have separate access and redistribution terms. Their complete author demographics and annotation agreement are not available in this repository. No original text or private regression phrases are distributed. This snapshot retains aggregate counts, manifests, hashes and code, but excludes all fitted weights, lexical tables and technical-name catalogs; see [data provenance](docs/data.md).
- [Reproduction instructions](REPRODUCTION.md) and [package verification](docs/verification.md) describe the checks actually performed. Reference frozen metrics were reproduced in a restored workspace. Later protocols require local data reconstruction and downloaded model artifacts. A complete rerun from an empty checkout was not verified. Fitted weights, derived inputs and intermediate predictions are not distributed, so the repository is a record of experiments rather than a self-contained executable benchmark. The offline checks validate the archived arithmetic, identifier disjointness and example scoring; they do not rerun inference.
- AI assistants were used for research assistance, experiment code, evaluation and drafting. This report is an exploratory project record, not a peer-reviewed paper. It summarizes the stored experiment outputs rather than claiming new measurements.

## Supplementary material

[Reference protocol and results](docs/results.md) · [Data provenance](docs/data.md) · [V2](experiments/contextual-typos/) · [V3](experiments/contextual-typos/v3-round/) · [V4](experiments/contextual-typos/v4-round/) · [V5](experiments/contextual-typos/v5-round/). Each experiment folder includes aggregate metrics and its own fixed protocol, where available.
