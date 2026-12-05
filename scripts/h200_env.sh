# Source after entering the Upwash repository root on an x86 compute node.
export UPWASH_PYTHON="$PWD/.venv/bin/python"
flock_venv="${DCLM_FLOCK_VENV:-/home/asciibase64/flock/.venv}"
flock_site=$("$flock_venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
fa3_build=/work/asciibase64/upwash/vendor/flash-attention/hopper/build/lib.linux-x86_64-cpython-314
export PYTHONPATH="$PWD/src:$PWD:${flock_venv%/*}:$flock_site:$fa3_build${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
