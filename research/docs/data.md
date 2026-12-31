# Data provenance and redistribution

The public snapshot includes selected IDs, external source hashes, aggregate metrics and experiment code. It excludes original sentences, third-party corpus files, fitted model weights, language-model count tables, derived lexical tables, technical-name catalogs and private regression artifacts. [Lexical data provenance](../data/NOTICE.md) documents the aggregate word and bigram counts used by the follow-up experiments. The original exporter is retained in `research/tools/`.

## Sources used in the experiments

| Source | Purpose |
|---|---|
| [Tatoeba downloads](https://downloads.tatoeba.org/exports/per_language/) | RU/EN naturally occurring sentences with synthetic physical typos and count LM |
| [ai-forever spellcheck benchmark](https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark) | RUSpellRU, MultidomainGold, GitHubTypoCorpusRu, MedSpellchecker annotations |
| [JFLEG](https://github.com/keisks/jfleg) | earlier English baseline dataset |
| [typing37k-clean](https://huggingface.co/datasets/MostLime/typing37k-clean) | derived annotated mobile observations from the Aalto typing study |
| [npm registry](https://github.com/npm/registry/blob/master/docs/REGISTRY-API.md) | package names and versions across eight general development categories |
| [GitHub Explore](https://github.com/github/explore) | public topic names used by the guard |

The hashes in `v2/source_hashes.txt`, `v3/source_hashes.txt` and
`v4/source_hashes.txt` preserve the historical source identity. The
reproduction entry point checks the subset used by V4 before fitting.
If the upstream server serves a newer corpus, obtain the exact historical
snapshot lawfully; do not replace its hash to make the experiment pass.
The split manifests do not contain sentence text.

The optional masked-LM experiment pins the model snapshots in the original
script: RuBERT-tiny2 (e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae), DistilBERT
(12040accade4e8a0f71eabdb258fecc2e7e948be). These are not distributed here.

## Rights and restrictions

Research access does not imply redistribution or commercial use rights.
Review each upstream license, dataset attribution requirements, and terms
before redistribution or deployment of the learned weights or rebuilt
language model. Tatoeba sentences are generally offered under CC BY 2.0 FR
and may carry other license metadata; JFLEG specifies CC BY-NC-SA.
Derived datasets may carry upstream restrictions. This repository does not
assert that the data/weight rights are cleared for commercial distribution.
The historical study had no private user typing records.
