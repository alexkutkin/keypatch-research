# V5: targeted doubled-consonant fallback

V5 tests a binary verifier on doubled consonants missed by V4. The V4
physical policy (HGB epoch 2, threshold 0.625, SAGE17 one-edit projection) accepts only missing or extra letters, adjacent swaps, and neighboring-key substitutions. Prior V4 test result: 259/269 accepted edits correct (96.28%), 259/279 physical-likely
OOV errors repaired (92.83%).

## Reproduction and fixed protocol

See [reproduction and input requirements](../../../REPRODUCTION.md) for a tested source staging helper, missing inputs, and explicit V5 verifier command.

The intermediate model files were reconstructed from pinned corpus and lexical data sources. All 11 source hashes match.
Rebuilt exact V1–V4 manifests and class counts. Recreated the V1 ranker and
cross-encoder with the same code, versions, seeds and data. The epoch 0, 1
and 2 checkpoints reproduced byte-identically, including SHA256
046ec905b5910759799b12daad079214e06c9ccb58773235b0f5a5f8ade87ee6
for epoch 2. Recreated the V4 physical HGB classifier on dev-full only
using the previously recorded recipe; report its exact hash comparison
separately. Do not treat reconstructed metrics as another independent V4
check.

V5 is 1,066 remaining previously unused real rows: 800 MultidomainGold and
266 RUSpellRU, excluding all exact normalized source/reference rows from V1–V4,
the initial 320-row test, and official SAGE train. No GitHub/medical/RNC rows
remain available in this partition. V5 manifest is frozen before scoring.
Same conservative metrics, unaligned changed tokens count wrong. This
dataset differs in domain distribution from V4; it is not guaranteed absent
from upstream models' pretraining.

Fallback only acts when the principal physical policy abstains on an
unknown lowercase Russian word. Exactly one known dictionary candidate
must remove one adjacent duplicate **consonant**. The pinned Qwen3.5-4B
Q4_K_M verifier sees only source context and the candidate, chooses KEEP or
that candidate, no free rewriting and no hardcoded personal words. Threshold
0.7 is anchored in prior dev evidence. Compare all eligible abstentions with
an additional source Wordfreq-zero guard; select based only on dev-full
(extra correct edits, zero incremental dev false edits, overall observed
precision at least 95%). Rule-only diagnostic is explicitly separate.
Freeze policy before V5 and report paired primary versus fallback.

Qwen GGUF revision 592c89a4284851bf7c6e8509ec9c6454b724449e
SHA256 c478fafc037139b593493aad0f81baf74a9b50fddbfe2a7e09b4007e24c2386d.
llama.cpp b13852 Linux x64 CPU archive SHA256
62927c0cfcea705df8f2186c2ccf180957b825a90ab811f158c3c24f7a341894.
Model inference is local loopback; no externally transmitted texts. Pinned
SAGE17/RuBERT/SAGE95 details in V4 report. No corpus text, user samples,
binary models or candidate-level raw predictions are included.

## Results: locked V5 test (1,066 real phrases)

| Policy | Accepted edit precision | Physical-likely OOV recall | All OOV recall | All one-edit reference recall |
|---|---:|---:|---:|---:|
| Reconstructed V4 primary | 285/306 (93.14%) | 285/311 (91.64%) | 285/454 (62.78%) | 285/694 (41.07%) |
| Primary + frozen binary verifier | 285/306 (93.14%) | 285/311 (91.64%) | 285/454 (62.78%) | 285/694 (41.07%) |
| Primary + rule-only diagnostic | 287/309 (92.88%) | 287/311 (92.28%) | 287/454 (63.22%) | 287/694 (41.35%) |

The frozen verifier made **zero additional edits** on three eligible primary
abstentions; the rule-only diagnostic made two correct and one incorrect
additional edit. No evidence of general improvement. The primary/fallback
changed 2/129 exactly clean rows and damaged 5/14,634 aligned clean
tokens, with seven unaligned changed tokens counted wrong. Both domains
missed the 95% edit-precision gate (MultidomainGold 233/250; RUSpellRU
52/56). Physical-likely edits are an operational proxy, not independently
verified keystroke errors.

Development-only policy selection found no qualifying fallback: the
full-dev fitted primary was 172/176 correct, and the proposed verifier
added zero correct and one wrong edit. Grouped out-of-fold diagnostic:
primary 160/168, fallback 161/170, physical recall 160/182 vs 161/182.
Private regression artifacts are omitted in this public snapshot.

The reconstructed HGB policy tuple SHA256 differs from the original V4
tuple (new 6644538b86439c903ef8cff917026242ee2febc7845deeb0ad22a9c7377d3fe5).
Although grouped dev OOF primary metrics reproduced V4, byte-identical
primary reconstruction is not established. The frozen policy and component
hashes are recorded.

Neither the development fallback nor the independent V5 precision test met the target. On these data the binary verifier did not improve the primary model. General grammatical error correction corpora do not reliably distinguish typing errors from spelling and stylistic changes. A separately annotated corpus of Russian technical conversation would test that distinction.
