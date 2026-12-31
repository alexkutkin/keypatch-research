# V4: source-only edit verifier, independent Russian benchmark

V3 reached 92.24% edit precision on 245 changes. V4 tests whether a cross-encoder and a larger contextual proposal model improve the result.

## Reproducibility and training

The intermediate workspace was rebuilt from pinned sources and earlier experiment code. All 11 original dictionary and corpus hashes match (`restored-source-hashes.txt`), as do the SAGE95 and RuBERT-tiny2 weight hashes. The three earlier split manifests, counts and normalized edit classes also match. Models were retrained.

- **Source-only candidates:** v2 dev 959 rows, 710 groups; v2 train 2,030 rows, 1,309 groups. Candidate generation does not inspect whether the source aligns to the reference. The training label is whether the candidate is the annotated one-edit replacement. Unaligned source groups remain present, and modified unmatched tokens are counted conservatively as wrong. The dictionary-known raw-word guard is fixed, not a claim that known words cannot be mistyped.
- **Small cross encoder**: source/one-word-edited source pair, CLS/first source and target subtokens, MLP. RuBERT-tiny2, 5,620 candidate pairs, 539 positive, one frozen encoder epoch then two fine-tuning epochs. Based on [Sorokin 2022](https://aclanthology.org/2022.emnlp-main.785/); not a reproduction of their published model. Initial gate failed on dev (174/184 = 94.57% precision, 174/281 = 61.92% OOV recall).
- **Large contextual proposal feature**: pinned SAGE 1.7B generates one-edit proposals locally (raw generated sentences never applied). Score candidates with contextual proposal flags, traditional ranker, noisy channel, masked context, cross-encoder, and grouped OOF dev calibration. The no-cross ablation is also included. Stronger dev policy 203/211 = 96.21% precision and 203/281 = 72.24% OOV recall.
- **Additional mixed training**: 2,000 source-only synthetic examples from real v2 training references only, balanced physical edit classes, and a hash-sampled native GERA training subset (all 95 annotated one-edit typo rows and 800 no-typo-label rows). One mixed epoch, 10,125 pairs, 1,344 positive (not test material). Did not improve the selected dev policy; do not infer generalization from training loss.
- Deterministic dev-only selection, grouped by normalized reference, never on V4. Three frozen policies: strongest OOV recall subject to observed >=95% precision, strongest physical-likely recall subject to >=95%, and exploratory >=90% precision recall policy. Physical-only filters candidate edit kind/keyboard geometry, never labels. All test edits, including skipped spelling types in broad recall denominator, are still counted honestly. `cross_all_policies_frozen.sha256` records policy and model hashes before test metrics; binary models not distributed.

## Independent tests

- V4: 1,033 fresh real rows (600 MultidomainGold, 400 RUSpellRU, 33 RNC) excluding exact normalized source/reference of v1, v2, v3, prior 320 sample and official SAGE train strings. Remaining GitHub and Med domains were exhausted; V4 distribution differs from V3 and is not guaranteed absent from upstream model pretraining. 668 aligned one-edit targets, 423 dictionary-OOV, 279 physical-likely OOV, 13,503 aligned unchanged tokens, 97 exact unchanged sentences.
- GERA: 1,305 official test rows, deduplicated against earlier experiments, 32 explicit required single-word one-edit `S:TYPO` annotations, 25 OOV, 18 physical-likely OOV. Other orthographic, grammatical and stylistic annotations deliberately left untouched; 1,274 rows have no such annotated typo, not necessarily flawless texts. This clean-heavy stress test is native-speaker school essays, not representative of conversational chat. [GERA pinned public repository](https://github.com/ReginaNasyrova/GERA/tree/cfdd4339043e38b3e5ef2d00d0d28692c7dc8a67), local research only; no explicit redistribution licence. No raw text or trained weights in this snapshot.
- Private regression cases and artifacts are omitted; they were not used in model fitting or threshold selection.


## Frozen independent results

All policies were selected on the development partition, not adjusted after test.

| Frozen policy | Exact edits / all emitted | Precision | Broad one-edit recall | OOV recall | Physical-likely OOV |
|---|---:|---:|---:|---:|---:|
| V4 selected conservative | 331/336 | 98.51% | 331/668 (49.55%) | 331/423 (78.25%) | 236/279 (84.59%) |
| V4 physical-only | 259/269 | 96.28% | 259/668 (38.77%) | 259/423 (61.23%) | 259/279 (92.83%) |
| V4 balanced exploratory | 387/414 | 93.48% | 387/668 (57.93%) | 387/423 (91.49%) | 266/279 (95.34%) |
| V4 fixed SAGE95 guard | 347/364 | 95.33% | 347/668 (51.95%) | 347/423 (82.03%) | 244/279 (87.46%) |

The physical-only policy reached 92.83% recall and 96.28% precision on the likely mechanical error subset. It changes 1/97 exact unchanged V4 rows, six of 13,503 unchanged tokens; all 10 wrong changes count against precision, including two unmatched. No claim of 95% recall over all errors. The 95% Wilson lower bound on 259/269 precision is 93.29% (independent-edit assumption; cluster uncertainty may be larger), so this is not a formal 95% lower confidence guarantee. The selected conservative policy lower bound is 96.56%; it sacrifices recall.

**GERA explicit-typo-only stress test:** selected 18/103 accepted = 17.48% strict precision, 18/25 OOV recall and 15/18 physical recall. Physical-only 18/47 = 38.30% strict precision, 18/25 OOV and 18/18 physical recall, 27/1274 rows without an annotated single-edit typo modified. Balanced 23/126 = 18.25% strict precision. A separate, transparently post-holdout annotation audit (`gera_diagnostic.py`) found that the physical-only policy's 29 non-typo changes consist of **28 other manually annotated orthography edits and one edit with no matching single-word annotation**. Selected policy: 18 explicit typos, 81 other annotated orthography, one annotated noun-case correction, three unmatched. This is diagnostic information, not a relabeling of strict typo precision after seeing test. The annotation categories expose the tension between mechanically plausible edit geometry and actual author intent. Both exact typo recall and stylistic/orthographic scope matter.

V4 uses a 1.7B model for proposals and a compact scorer. These results do not measure application performance or memory use.

## Limits

The GERA results show that edit geometry does not distinguish typing errors from spelling corrections. The V4 result therefore cannot establish accuracy on informal Russian writing. A separate corpus of real typing mistakes and intentional jargon would provide a direct test. 

