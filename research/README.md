# Experiments

[Research report](REPORT.md) summarizes the methods, findings and limitations.

The study began with adjacent transpositions and accidental RU/EN keyboard layout changes. Later experiments expanded to one-letter insertion, deletion and substitution and evaluated annotated Russian text.

## Experiment index

| Experiment | Material |
|---|---|
| Reference V2–V4b: rule-based candidates, corpus counts and LightGBM | [Methods and results](docs/results.md), [original Russian report](docs/report-ru.md) |
| Count-model and morphology follow-up | [V4 follow-up](experiments/v4-follow-up/) |
| Candidate generation and compact classifier | [Native baseline follow-up](experiments/native-v2/) |
| Natural Russian spelling errors | [Real typo audit](experiments/real-typos/) |
| Contextual candidate ranking and constrained LLM selection | [V1–V2](experiments/contextual-typos/) |
| Source-only scoring and larger contextual proposal model | [V3](experiments/contextual-typos/v3-round/) |
| Cross-encoder and strict typo-only evaluation | [V4](experiments/contextual-typos/v4-round/) |
| Doubled-consonant verifier | [V5](experiments/contextual-typos/v5-round/) |

## Reproduction

[Reproduction notes](REPRODUCTION.md) separate the runnable offline checks from historical model experiments. The original runner and contextual scripts are preserved for inspection. The public snapshot does not distribute fitted weights, technical-name catalogs or lexical tables, so the complete historical pipelines cannot run from a clean checkout alone.

## Research inputs and outputs

- `v4_engine.py`, `v4_lm.py`, `v4_train*.py`: reference candidate generation, scoring and training.
- `v4_guard_priority.py`: abstention and technical-term protection.
- `v4_data.py`, `v4_final_data.py`, `v4_extra_data.py`: dataset construction.
- `ru_slice.py`: language-specific evaluation.
- `v2/`, `v3/`, `v4/`: frozen manifests, policies and metrics.
- `data/`: provenance of excluded lexical counts ([notice](data/NOTICE.md)).
- `experiments/`: follow-up code and results.

[Data provenance](docs/data.md) lists the sources, hashes and licensing restrictions. The original corpus text, derived lexical tables, trained weights and external model files are not bundled.
