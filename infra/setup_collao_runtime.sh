#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
runtime=${1:?Uso: setup_collao_runtime.sh tts|omni}
case "$runtime" in
  tts|omni) ;;
  *) exit 2 ;;
esac
environment=".venv-collao-$runtime"
python_bin="$environment/bin/python"
if [[ ! -x "$python_bin" ]]; then
  uv venv --python 3.11 "$environment"
fi

common=(torch==2.8.0+cu128 torchaudio==2.8.0+cu128
        librosa==0.11.0 'soundfile>=0.13.1' 'jiwer>=4,<5' python-dotenv)
if [[ "$runtime" == omni ]]; then
  uv pip install --python "$python_bin" --torch-backend cu128 \
    --index https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cu128 \
    omnilingual-asr==0.2.0 fairseq2==0.6.0 datasets==4.5.0 numpy==1.26.4 pyarrow==25.0.1 "${common[@]}"
  PYTHONPATH=evaluation "$python_bin" -c 'import eval_omni_collao; from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline'
else
  uv pip install --python "$python_bin" --torch-backend cu128 \
    transformers==5.20.2 datasets==5.0.1 "${common[@]}" \
    'accelerate>=1.2,<2' 'Cython>=3,<4' 'setuptools<81' matplotlib tensorboard
  (
    cd tts/finetune_hf_vits/monotonic_align
    "$OLDPWD/$python_bin" setup.py build_ext --inplace
  )
  "$python_bin" tts/finetune_hf_vits/run_vits_finetuning.py --help >/dev/null
fi
"$python_bin" -c 'import torch; assert torch.cuda.is_available(); print(torch.empty(1, device="cuda").device, torch.cuda.get_device_name(0))'
uv pip freeze --python "$python_bin"
