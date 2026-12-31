# Research results and methodology

## Problem and design

Repair a selected span of ordinary or mixed technical Russian and English
text. Allowed hypotheses are KEEP, exchange two consecutive letters, map
between physical RU/EN keyboard layouts, and compose a layout map with one
exchange. The engine considers punctuation that belongs to the physical
layout mapping and preserves offsets. It does not intentionally normalize
style or generate additional words. Uncertain changes should be rejected.

A count language model was fitted to the normalized Tatoeba training
partition (2,358,016 sentences; 197,106 vocabulary entries; 2,201,527
bigrams; 5,537,565 trigrams). It supplies word/character n-gram evidence,
morphological knowledge, candidate-neighbor context, and continuity of
layout runs. LightGBM scores 87 candidate features. Thresholds compare
scores and margins against KEEP. The final priority guard adds protection
for plausible technical terms and cross-script conversions that conflict
with local language evidence. The guard was chosen on validation and
evaluated on separate final datasets.

## Protocol

- Partition Tatoeba by normalized sentence hash; exclude previous selected
  IDs. Separate train, validation and final test data, including clean controls.
- V4a was evaluated on a new synthetic test; V4b candidate changes were
  developed from validation failures, with a different final sample.
- Generated corruption strata: adjacent swap, wrong layout, distinct
  swap/layout words, both operations on one word, consecutive wrong layout.
- Natural data are reported separately. An observed wrong word inserted into
  corrected context is not identical to unrestricted original typing.
- Measure recall (correctly fixed corrupted chunks / all corrupted chunks),
  edit precision (correct edits / all edits), exact whole dirty-selection
  recovery and false changes to originally clean selections. A chunk is the
  unit recognized by the correction engine; not simply a whitespace token.
- Guard mask and decision thresholds were chosen on validation, not from
  specific final test examples. Exact split IDs and policies are retained.

## Synthetic final (2,100 corrupted + 2,100 clean selections)

| Variant | Chunks corrected | Recall | Edit precision | Dirty selections exactly recovered | Clean selections changed |
|---|---:|---:|---:|---:|---:|
| V3 safe | 2228/3122 | 71.36% | 94.25% | 1237/2100 | 8/2100 |
| V3 max | 2287/3122 | 73.25% | 93.27% | 1280/2100 | 23/2100 |
| V4a | 2926/3122 | 93.72% | 99.66% | 1910/2100 | 1/2100 |
| V4b, unguarded | 3107/3122 | 99.52% | 99.62% | 2084/2100 | 2/2100 |
| **V4b, priority guard** | **3042/3122** | **97.44%** | **99.61%** | **2020/2100** | **2/2100** |

Candidate oracle for V4b: 3122/3122, on this generated sample only.
V4b has higher synthetic recall but higher real technical-control damage.
The guarded model is recommended to preserve deliberate English words in
Russian text; it trades 2.08 percentage points of synthetic recall for
fewer false changes in real technical prose.

### Russian-only synthetic final (same experiment, language slice)

| Corruption class | Corrected / corrupted chunks | Recall |
|---|---:|---:|
| Adjacent swap | 198/198 | 100.00% |
| Single wrong layout | 177/206 | 85.92% |
| Independent swap and layout | 398/430 | 92.56% |
| Same word layout + swap | 196/207 | 94.69% |
| Consecutive wrong layout | 534/537 | 99.44% |
| Total | 1503/1578 | 95.25% |

There were 1,050 dirty Russian selections, 975 exact whole-selection
recoveries (92.86%), 1,511 total edits (99.47% precision) and one changed
clean selection. Unguarded Russian recall was 1568/1578 (99.37%), but the
technical controls below demonstrate why that is not the recommended
default. These are counts from `v4/ru_slice_metrics.json`.

## Observed natural Russian adjacent swaps

For the three additional Russian annotated datasets, deduplicate normalized
gold text across sources, extract one observed transposition per annotated
target, and insert that observed typo into its corrected context. The
GitHub RU rows are the previously frozen natural sample. Each dirty row is
paired with its clean control.

| Source | Fixed / dirty chunks | Total edits | Clean controls changed |
|---|---:|---:|---:|
| RUSpellRU test | 35/40 | 38 | 0/40 |
| MultidomainGold test | 110/114 | 121 | 3/114 |
| MedSpellchecker test | 24/24 | 24 | 0/24 |
| GitHubTypoCorpusRu | 16/20 | 16 | 0/20 |
| Total | 185/198 (93.43%) | 199 (92.96% precision) | 3/198 |

183/198 entire dirty selections were exactly recovered. The strict
case-preserving non-acronym slice fixed 185/191 (96.86%): this smaller
denominator is not an overall recall claim. These datasets are small,
and observed typo extraction is not an unrestricted real-world test.

Observed EN mobile isolated swaps: 133/158 (84.18%), 133/140 precision
(95.00%) and 1/158 clean selections changed. For the narrower strict
case-preserving non-acronym subset: 133/145 (91.72%). Whole observed
mobile transcripts: 90/107 erroneous chunks fixed (84.11%), 90/94 edit
precision (95.74%), 88/105 whole dirty selections recovered and 1/105
clean controls changed. Mobile and isolated rows share source material;
they are not independent replications.

## Clean technical controls

| Technical controls | V3 safe | V4b unguarded | V4b priority guard |
|---|---:|---:|---:|
| 400 earlier GitHub controls, changed | 9 | 27 | 10 |
| 208 fresh final controls, changed | 3 | 13 | 4 |

The guard reduces erroneous changes but does not beat V3 on technical
controls. The study did not use private typing logs or test personalized vocabulary.

On 80 synthetic concatenated long selections, 569/590 corrupted chunks
were corrected (96.44%), but only 64/80 entire selections were exactly
correct (80%). This illustrates why chunk recall is not document accuracy.

## Optional neural context experiment

RuBERT-tiny2 (29.3M) and DistilBERT (67.0M) masked-language-model scoring
were evaluated with the same restricted hypotheses, not free generation.
It added one natural EN mobile correction (134/158) while edit precision
fell to 134/143, compared with 133/140. The extra computation was not
justified for the selected default.

## Runtime

Resident Linux CPU inference for 200 short selections: P50 1.90 ms,
P95 4.79 ms, P99 8.52 ms. For 80 longer selections (median 678 characters):
14.87 / 21.20 / 24.93 ms. These measurements exclude cold startup and application overhead.

## Limits

Synthetic accuracy depends on generator and candidate scope. No reliable
desktop wrong-layout corpus was obtained. Natural real-error samples were
small and specifically extracted for the problem at hand; an independent
representative corpus of mixed-domain selections and actual desktop keyboard
errors is needed before claiming 96–97% general Russian accuracy. 

## Prior art

- [Sorokin (2017), Russian spelling correction](https://aclanthology.org/W17-1408/):
  morphology, contextual evidence, language-model scale.
- [Brill and Moore (2000)](https://aclanthology.org/P00-1037/) and
  [Fivez et al. (2017)](https://aclanthology.org/W17-2317/): noisy-channel
  spelling correction, context and character/word evidence.
- [CRASpell (2022)](https://aclanthology.org/2022.findings-acl.237/):
  contextual robustness;
  [GECToR (2020)](https://aclanthology.org/2020.bea-1.16/): localized edits.
- [GitHub Typo Corpus (2020)](https://aclanthology.org/2020.lrec-1.835/)
  and [Aalto mobile typing data](https://userinterfaces.aalto.fi/typing37k/):
  real rather than generated errors.
- [Salazar et al. (2020)](https://aclanthology.org/2020.acl-main.240/) and
  [Kauf and Ivanova (2023)](https://aclanthology.org/2023.acl-short.80/):
  masked-LM pseudo-likelihood scoring.
- [SelectiveNet (2019)](https://proceedings.mlr.press/v97/geifman19a.html):
  selective prediction and abstention.

These papers motivate the approaches; none of their published measurements
are presented as measurements of Keypatch.
