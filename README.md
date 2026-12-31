# Keypatch: selective typing-error correction

An exploratory NLP study of Russian and English typing errors. The goal is to correct accidental typing mistakes while preserving intentional wording and style.

On a Russian benchmark of likely mechanical errors, a contextual classifier corrected 259/279 targets with 96.28% edit precision. On a further test it corrected 285/311 with 93.14% precision. The data do not establish reliable typo-only correction in conversational Russian.

## Results

| Evaluation | Recall | Edit precision |
|---|---:|---:|
| [Observed Russian transpositions](research/docs/results.md#observed-natural-russian-adjacent-swaps) | 185/198 (93.43%) | 185/199 (92.96%) |
| [Contextual V4, likely mechanical OOV errors](research/experiments/contextual-typos/v4-round/) | 259/279 (92.83%) | 259/269 (96.28%) |
| [Contextual V5, likely mechanical OOV errors](research/experiments/contextual-typos/v5-round/) | 285/311 (91.64%) | 285/306 (93.14%) |
| [GERA, all explicitly annotated one-edit Russian typos](research/experiments/contextual-typos/v4-round/) | 18/32 (56.25%) | 18/47 (38.30%, strict) |
| [Synthetic RU/EN swaps and layout errors](research/docs/results.md) | 3,042/3,122 (97.44%) | 99.61% |

The V4 and V5 datasets have different domain distributions, and V5 reconstructs the V4 model rather than reusing its exact fitted bytes. These are not repeated evaluations of an identical model on the same data. The likely mechanical subset restricts dictionary-unknown words to plausible single-character keyboard mistakes. It does not measure author intent.

The V5 binary Qwen verifier made zero additional changes on three eligible abstentions. V5 broad one-edit recall was 285/694 (41.07%). On GERA, 28 of the 29 changes outside the strict typo target matched other annotated spelling errors.

## Inspect the evidence

Read the [research report](research/REPORT.md) for methods, related work, datasets, model selection, baselines, results and limitations. The [experiment index](research/README.md) links the original scripts, manifests and aggregate metrics. The [data statement](research/docs/data.md) covers provenance and rights.

Run the offline checks with Python 3.12 or later; no dependencies, network access, corpus or model downloads are required:

```sh
python -m unittest discover -s tests -v
python -m audit.check_results
```

These checks exercise edit classification and metric accounting on invented examples, validate archived aggregate counts and checksums, and check manifest source-ID disjointness. They do not reproduce predictions or certify dataset labels. See the [reproduction notes](research/REPRODUCTION.md) for the distinction and the inputs needed for full reruns.

This is a research snapshot, not an installable application. It excludes original corpus records, fitted weights, derived lexical tables, private regression artifacts and earlier application history. No general accuracy or performance claim is made.
