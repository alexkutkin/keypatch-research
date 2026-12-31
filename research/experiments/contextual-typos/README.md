# Contextual edit selection

V1 and V2 separate candidate generation from verification. The target was at least 95% edit precision on independent real text without discarding most errors. Later tests are in [V3](v3-round/), [V4](v4-round/) and [V5](v5-round/).

## Methods and protocol

- Russian one-letter insertion/deletion/substitution/adjacent-transposition
  candidates from OpenCorpora morphology (pymorphy3 + dictionary), Wordfreq,
  native unigram/bigram files and ruspell suggestions. RuBERT-tiny2 scores
  masked context. The SAGE 95M sequence-to-sequence model contributes candidates,
  never unrestricted output. Every candidate is a replacement of one original
  word; original punctuation and case are preserved by the demonstrated patch
  layer, not by generation. The token guard is insufficient for technical text and code.
- Train ranker and gate using grouped out-of-fold predictions. V1 used SAGE's
  official training split, which the pretrained SAGE model likely saw; near-perfect
  v1 dev metrics with SAGE proposals are contaminated and explicitly rejected.
  V2 uses 2,030 training, 959 dev and 971 new test rows from disjoint slices of
  official SAGE **test** splits and RNC social-media normalization. Exclude prior
  V1 and 320-row neural sample IDs as well as normalized source/reference
  overlaps and official SAGE train strings. Never re-tune on V2 test after
  reporting it. Metadata manifests contain only source IDs and counts.
- Character edit classes and aligned token references are defined in freeze.py.
  OOV means the original lowercase word is unknown to the morphology dictionary.
  This is a relevant but not exhaustive typo subset: valid words can also be
  mistyped, and some OOV tokens are names or deliberate slang. Report broad
  one-edit recall separately, and a physical-likely OOV slice (missing/extra/swap
  or adjacent Russian-key substitution) separately. Neither proves mechanical
  intent of every gold edit. Unaligned text is not part of scored token pairs;
  no claim of general sentence or formatting accuracy. Some references leave
  spelling errors deliberately unchanged; do not relabel after seeing outputs.

## Results

V2 held-out 971 records, 500 aligned one-letter/swap errors, 268 OOV.
Candidate oracle **260/268 = 97.0%** OOV, 298/500 broad. Top rank conditional
on candidate generation is 249/268 = 92.9% OOV with teacher-forced SAGE evidence;
this is not automatic correction: clean OOV words must not be changed.
There are 234 reference-equal OOV candidate groups on this holdout.

| Policy | Correct/changes | Precision | Broad recall | OOV recall |
|---|---:|---:|---:|---:|
| V2 ensemble, conservative dev policy | 66/67 | 98.5% | 66/500 = 13.2% | 65/268 = 24.3% |
| Exact-edit teacher-forced SAGE evidence | 123/126 | 97.6% | 123/500 = 24.6% | 114/268 = 42.5% |

Teacher-forced score evaluates candidate vs identity under the same source
sentence and exact local replacement prefix. It does not choose free rewrites.
The high precision is achieved partly by abstaining; it is not the final result.

### Constrained local LLM selection

Run local Qwen3.5 2B Q5_K_M via llama.cpp; display a word in context with
0=keep and a short candidate list, use grammar for a single option digit.
Private smoke examples are excluded from this snapshot. On the fixed 325 dev + 500 holdout rows
(all groups scored; 515 requests, candidate order deterministically shuffled):

| Policy (same 500 test rows) | Correct/changes | Precision | Broad recall | OOV recall |
|---|---:|---:|---:|---:|
| Qwen2B constrained raw | 98/127 | 77.2% | 98/279 = 35.1% | 85/140 = 60.7% |
| Confidence intersection | 27/28 | 96.4% | 27/279 = 9.7% | 25/140 = 17.9% |
| Learned hybrid gate | 101/103 | 98.1% | 101/279 = 36.2% | 97/140 = 69.3% |

Hybrid dev grouped OOF precision 54/58 = 93.1%, below 95% target, test 1
changed clean token out of 6,188. Physical-likely OOV recall 74/104 = 71.2%.
A hard OOV/known-candidate guard explored *after* this test gives 104/140 OOV
recall, 104/106 precision on these rows, but dev 61/65 = 93.8%; treat as
development diagnostic, not new blind test.

Qwen3.5 4B Q4_K_M on paired 175 dev rows / 120 groups: 49/80 correct changes
versus 34/54 for 2B (61.3% / 63.0%), higher recall and lower precision. The 4B model was tested further in V3 and V5.

## Reproduction and licenses

Use a local working directory. Obtain exactly matching lexical tables (not bundled; see [provenance](../../data/NOTICE.md)) and the corpora
from [real-typos](../real-typos/README.md), pinned models and Python dependencies.
Copy scripts from v1 into that working directory and v2 into its v2/ child,
link data, corpora, sage95, rubert directories into v2. Run freeze.py,
sage_preds.py, context_rank.py oov, fit_context.py oov, augment.py, fit_context.py
ensemble; then v2/freeze_v2.py and the corresponding v2 stages using shared code
but v2/fit_context.py, plus sage_evidence.py and fit_context.py evidence.
For Qwen use a localhost-only llama-server with the pinned GGUF and
`qwen_eval.py`, followed by `qwen_hybrid.py`. `qwen_alt.py` supports a separate
tag, port and dev-only probe. The user-provided examples are not part of the
repo or training corpus. Manifests and aggregate metrics contain no source
text. Models/third-party data not included; respect the upstream licenses.

- SAGE 95M revision ed51b4a46603931380951a3d8456685c9215864f, MIT.
- RuBERT-tiny2 revision e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae, MIT.
- Qwen3.5 2B conversion vultr/Qwen3.5-2B-GGUF revision
  eefa5164a6ef76f9a5577945555392c79a77686c, Q5_K_M.
- Qwen3.5 4B conversion vultr/Qwen3.5-4B-GGUF revision
  592c89a4284851bf7c6e8509ec9c6454b724449e, Q4_K_M.
- llama.cpp b13852 Linux x64; hash in model_sources.txt.
- PyTorch 2.6.0 CPU, transformers 4.48.3, pymorphy3 2.0.6,
  Wordfreq 3.1.1, ruspell 0.5.7, scikit-learn 1.8.0. Source dataset hashes
  are unchanged from prior audit. No text sent to remote model APIs.

