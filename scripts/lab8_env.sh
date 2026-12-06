# Source from the Upwash root on nano4. Use the project's Torch/Transformers alongside Flock.
export LAB8_ROOT="${LAB8_ROOT:-/work/$USER/upwash/lab8}"
export LAB8_ASSETS="$LAB8_ROOT/assets/d652af6d8df8391bb9e98c77bbd496d3a5efd478"
flock_root="${FLOCK_ROOT:-$HOME/flock}"
site_path=lib/python3.14/site-packages
fa3_path="${UPWASH_FA3_PATH:-/work/$USER/upwash/vendor/flash-attention/hopper/build/lib.linux-x86_64-cpython-314}"
export PYTHONPATH="$PWD/src:$PWD:$PWD/.venv/$site_path:$flock_root:$flock_root/.venv/$site_path:$fa3_path"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=8
# Every process group fits on one node, including packed multi-node allocations.
# Use loopback for socket bootstrap; NCCL still uses the H200 NVLink fabric.
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export WANDB_MODE=online WANDB_ENTITY=cerulean-labs WANDB_PROJECT=lab8
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi
export WANDB_BASE_URL=https://flock-api.cerulean.works
export FLOCK_EVAL_HUB="${FLOCK_EVAL_HUB:-$LAB8_ROOT/eval-hub}"
export WANDB_DIR="$LAB8_ROOT/wandb"
mkdir -p "$LAB8_ROOT/logs" "$WANDB_DIR"

