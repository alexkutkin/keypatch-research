# V3: independent Russian typo benchmark, December 31

The stronger frozen pipeline reached 92.24% precision on the independent test, below the 95% target.

## Protocol

880 real annotated rows (30 GitHubTypoCorpusRu, 100 MedSpellchecker, 250 MultidomainGold, 250 RUSpellRU, 250 RNC), exact normalized source and reference excluded from v1/v2, the initial 320-row test, and official SAGE train. IDs in v3/manifest.json. These are new rows relative to our fitted candidate/gate models, not guaranteed unseen by upstream pretrained models. The already executed full-corpus baseline audit may have included these rows. Evaluation is one-character insertion, deletion, transposition or substitution, not all grammar/spelling tasks. Dictionary OOV means pymorphy3 does not recognize source word, not a proof of typo. Physical-likely OOV means insertion/deletion/transposition/near-key substitution.

Fit on v2 development (959 rows), grouped OOF by normalized corrected text. Freeze two policies and exact artifact checksums before v3 metrics. Corrected the channel denominator for empty strings and clamped probability before final fits; pre-fix exploratory figures should not be used. Candidate generation for v3 never conditions on whether a word aligns to gold; the old v2 feature generation did discard unaligned words, a development/test mismatch found during audit. Source-only V3 counts unaligned modifications as incorrect. Its precision is therefore stricter than in some earlier reports. Test labels were not reclassified after evaluation. The next development data must also include all source-only candidate groups, with an alignment/ambiguity policy fixed prospectively.

## Results (same 880 V3 rows)

| method | exact accepted changes | precision | all one-edit recall | OOV recall | physical-likely OOV | clean token damage | exact clean rows changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| lightweight cascade | 201/223 | 90.13% | 201/481 | 201/272 (73.90%) | 147/181 (81.22%) | 5/9769 | 2/149 |
| dedicated SAGE 1.7B proposal + logistic cascade | 226/245 | 92.24% | 226/481 (46.99%) | 226/272 (83.09%) | 158/181 (87.29%) | 6/9769 | 1/149 |

The stronger dev policy had 228/240 exact edits (95%), 228/281 OOV recall (81.14%). On test, 11/245 changes had no assignable reference word and were conservatively counted as wrong; the other 8 wrong changes also count against precision. Two-sided Wilson 95% lower confidence bound on observed precision is 88.2% under independent changes (illustrative, not a cluster-aware guarantee). The 149 exact clean rows are separate from clean words within dirty rows. Same-test baselines in v3-baselines.json: raw SAGE95 projected one-edit changes 248/324, dictionary-guarded 210/230; raw Ruspell 162/214. No free rewriting of source text is applied.

Primary method: enumerate possible mechanical edits, use RuBERT masked score + SAGE95 exact candidate likelihood + traditional noisy-channel and corpus frequencies, reject existing dictionary words, classifier decides. Cascades only ask Qwen2B when independent SAGE proposes a missing/extra/swapped letter or a repeated-letter candidate is present. For the special unique duplicated-consonant case, a Qwen4B binary candidate verifier, threshold .7, can repair a source-only abstention. The stronger method adds a source-preserving one-edit projection from the official SAGE 1.7B model, not its free corrected text. The 1.7B teacher-forced scores alone did not materially improve dev. Raw Qwen alternative IDs are sensitive to prompt/order; no claim that Qwen is a reliable standalone proofreader. 4B full chooser was deprioritized, only targeted duplicate verifier evaluated. Models ran on a local CPU. The repository excludes corpus text and external neural model weights.

## Prior art / reproducibility

- [Brill and Moore (2000), noisy channel](https://aclanthology.org/P00-1037/)
- [Sorokin et al. (2017), Russian spelling corrections](https://aclanthology.org/W17-1408/)
- [Sorokin (2022), ranking elementary edits](https://aclanthology.org/2022.emnlp-main.785/) and [GECToR](https://aclanthology.org/2020.bea-1.16/): next cross-encoder experiment, not yet evaluated.
- [Official SAGE 1.7B](https://huggingface.co/ai-forever/sage-v1.1.0), revision 0677d3c457c4088a7146118554fe82c2e8eb86bd, 6,961,484,928 bytes, SHA256 fd500038a683bd85df36c46581e85a5d595cf46a1a69660567b7023f50886421; tokenizer FRED-T5-1.7B revision fbff67a8b062bb34656fe27794b7874b63f54db8. BF16 CPU test on cloud. Earlier pinned inputs/models: contextual-typos/model_sources.txt, v1/v2 manifests and scripts.
- [GERA](https://github.com/ReginaNasyrova/GERA/tree/cfdd4339043e38b3e5ef2d00d0d28692c7dc8a67): native Russian school essays annotated by linguists, official 1,305 deduplicated test sentences with 32 required single-word one-edit S:TYPO annotations, 4,505 training rows and 771 dev. GERA typo-only manifest is prep, not a quality result. Keep other grammar/spelling edits untouched, assess false changes on clean-heavy text. No explicit redistribution licence, local research only; source data not committed.

This snapshot assumes prior contextual-typos research lab layout (root v1 data, v2/ frozen splits, v3/ new manifest, pinned models and vendor dependencies). Recreate base candidate files using prior scripts then source-only context_rank.py and sage_evidence.py from v3. Judge scripts read candidate JSONL and output local per-group predictions; never commit them. For the final two frozen policies: run cascade_duplicate70_v3.py fit (no args = lightweight); cascade_duplicate70log_v3.py fit sage17gen; then run test no_llm and test sage17gen respectively (requires local model predictions; compare v3-policy-freeze.sha256, JSON/pickle may vary with dependency versions). baseline_v3.py produces same-holdout comparisons. Neither policy was tuned on the test set.
