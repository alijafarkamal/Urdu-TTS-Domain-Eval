#!/usr/bin/env bash
# Push the evaluation bundle (manifest + audio + run_eval_main.py) to Kaggle and run it on a T4 GPU.
# Needs a Kaggle API token in ~/.kaggle/kaggle.json (never commit it). Usage: bash run_on_kaggle.sh BUNDLE_DIR
set -euo pipefail
B="$1"
U="${KAGGLE_USERNAME:-$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])")}"
DS=urdu-tts-eval-bundle; KN=urdu-tts-eval-run
K=$(mktemp -d); cp "$(dirname "$0")/../run_eval_main.py" "$K/run_eval.py"
echo "{\"title\":\"$DS\",\"id\":\"$U/$DS\",\"licenses\":[{\"name\":\"other\"}]}" > "$B/dataset-metadata.json"
cat > "$K/kernel-metadata.json" <<J
{"id":"$U/$KN","title":"$KN","code_file":"run_eval.py","language":"python","kernel_type":"script",
 "is_private":true,"enable_gpu":true,"machine_shape":"NvidiaTeslaT4","enable_internet":true,"dataset_sources":["$U/$DS"],"competition_sources":[],"kernel_sources":[]}
J
kaggle datasets status "$U/$DS" >/dev/null 2>&1 && kaggle datasets version -p "$B" -m update -r zip -q || kaggle datasets create -p "$B" -r zip -q
until kaggle datasets status "$U/$DS" | grep -q ready; do sleep 20; done
kaggle kernels push -p "$K"
until kaggle kernels status "$U/$KN" | tr A-Z a-z | grep -Eq 'complete|error|cancel'; do sleep 60; done
kaggle kernels output "$U/$KN" -p results -q
