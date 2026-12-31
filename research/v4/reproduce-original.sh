#!/usr/bin/env bash
set -euo pipefail
# From archive root, on CPU Linux. External corpus bytes not included.
mkdir -p v2 v3 v4
python -m venv .venv
source .venv/bin/activate
pip install -r v3/requirements-tested.txt
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
for l in rus eng; do curl -fLsS "https://downloads.tatoeba.org/exports/per_language/$l/${l}_sentences.tsv.bz2" -o "v2/$l.tsv.bz2"; done
for file in RUSpellRU/train RUSpellRU/test MultidomainGold/test; do
  curl -fLsS "https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark/resolve/main/data/$file.json" -o "v3/${file/\//_}.json"
done
for s in dev test; do for f in src ref0 ref1 ref2 ref3; do
 curl -fLsS "https://raw.githubusercontent.com/keisks/jfleg/master/$s/$s.$f" -o "v3/jfleg_$s.$f"
done; done
curl -fLsS 'https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark/resolve/main/data/GitHubTypoCorpusRu/test.json' -o v4/github_ru.json
curl -fLsS 'https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark/resolve/main/data/MedSpellchecker/test.json' -o v4/med_ru.json
curl -fLsS 'https://huggingface.co/datasets/MostLime/typing37k-clean/resolve/main/data/typing37k_clean.jsonl' -o v4/typing_en.jsonl
sha256sum -c v4/source_hashes.txt
sha256sum -c <(head -2 v2/source_hashes.txt)
sha256sum -c <(grep -E 'v3/(RUSpellRU|MultidomainGold|jfleg_)' v3/source_hashes.txt)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python v3_data.py
python v4_data.py
python v4_lm.py
python - <<'PY'
import v4_train,v4_engine_a
v4_train.e=v4_engine_a
v4_train.main()
PY
cp v4/model.txt v4/model_a.txt
cp v4/metrics.json v4/metrics_a.json
cp v4/policies_frozen.json v4/policies_a.json
python v4_final_data.py
python v4_extra_data.py
python v4_train_b.py
python v4_tech_data.py
python v4_guard_balanced.py
python v4_guard_priority.py
python v4_latency.py
# Optional neural context experiment, exact model snapshots, no remote code:
export HF_HOME="$PWD/hf-cache" HF_HUB_DISABLE_XET=1
python - <<'PY'
from huggingface_hub import snapshot_download
for name,rev in [('cointegrated/rubert-tiny2','e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae'),('distilbert/distilbert-base-uncased','12040accade4e8a0f71eabdb258fecc2e7e948be')]:
 snapshot_download(name,revision=rev,allow_patterns=['*.json','*.txt','model.safetensors'])
PY
python v4_mlm.py
