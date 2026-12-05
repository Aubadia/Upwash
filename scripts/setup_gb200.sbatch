#!/usr/bin/env bash
#SBATCH --job-name=upwash-gb200-setup
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:45:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
[[ $(uname -m) == aarch64 ]]
root="${UPWASH_GB200_ROOT:-/work/asciibase64/upwash/gb200}"
mkdir -p "$root/bin"
export UV_CACHE_DIR="$root/uv-cache" UV_PYTHON_INSTALL_DIR="$root/python" UV_NO_PROGRESS=1
uv="$root/bin/uv"
if [[ ! -x "$uv" ]]; then
    archive=$(mktemp "$root/uv.XXXXXX")
    trap 'rm -f "$archive"' EXIT
    curl --fail --silent --show-error --location --retry 3 \
        https://github.com/astral-sh/uv/releases/download/0.13.7/uv-aarch64-unknown-linux-gnu.tar.gz \
        --output "$archive"
    tar -xf "$archive" --strip-components=1 -C "$root/bin" uv-aarch64-unknown-linux-gnu/uv
fi
if [[ "${1:-}" == --olmo ]]; then
    "$uv" python install 3.11
    if [[ ! -x "$root/olmo-venv/bin/python" ]]; then
        "$uv" venv --python 3.11 "$root/olmo-venv"
    fi
    python="$root/olmo-venv/bin/python"
    torch_wheel='https://download-r2.pytorch.org/whl/cu132/torch-2.15.0%2Bcu132-cp311-cp311-manylinux_2_28_aarch64.whl#sha256=eab225d21ae03c21981417fedbfda1cd3e73bf3ea51bd24fb187b77f5bf8fb28'
    "$uv" pip install --python "$python" "torch @ $torch_wheel" \
        'ai2-olmo==0.6.0' 'transformers==4.50.3' 'huggingface-hub==0.36.2' \
        'tokenizers==0.21.4' 'safetensors==0.8.0' 'numpy==1.26.4' 'datasets==3.5.0' \
        'pyarrow==19.0.1' 'pandas==2.2.3'
    "$python" -c 'import torch; from hf_olmo import OLMoForCausalLM; print(torch.cuda.get_device_name(), OLMoForCausalLM.__name__)'
    exit
fi

"$uv" python install 3.14.10
if [[ ! -x "$root/venv/bin/python" ]]; then
    "$uv" venv --python 3.14.10 "$root/venv"
fi
python="$root/venv/bin/python"
requirements="$root/upwash-requirements.txt"
"$uv" export --frozen --no-hashes --no-emit-project --no-dev --no-header --no-annotate \
    | sed '/^torch==/d' > "$requirements"
torch_wheel='https://download-r2.pytorch.org/whl/cu132/torch-2.15.0%2Bcu132-cp314-cp314-manylinux_2_28_aarch64.whl#sha256=0afcc52839d307e8196e5581dab40741cae10f0ef59d2dc0e3ec0cd57fb66a2b'
"$uv" pip install --python "$python" -r "$requirements" "torch @ $torch_wheel" \
    'flash-attn-4[cu13]==4.0.0b41' 'nvidia-cutlass-dsl==4.8.1' \
    'datasets>=5.1.0' 'accelerate>=1.15.0' 'sentencepiece>=0.2.3'
"$uv" pip freeze --python "$python" > "$root/resolved-requirements.txt"
"$python" - <<'PY'
import platform
import torch
from flash_attn.cute import flash_attn_func

capability = torch.cuda.get_device_capability()
assert capability == (10, 0), capability
assert torch.__version__ == "2.15.0+cu132", torch.__version__
print(platform.machine(), torch.__version__, torch.cuda.get_device_name(),
      capability, flash_attn_func.__module__)
PY
