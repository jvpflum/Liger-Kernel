#!/bin/bash
# Correctness + benchmark for the low_memory FLCE branch on one GPU.
# Usage: bash run_gpu.sh [VENV_DIR] [SHAPES]   (bench_flce_lowmem.py must sit next to this script, or BENCH=path)
# Works on the studio rig (WSL) and on a Runpod pytorch image (no venv arg).
set -u
[ -n "${1:-}" ] && source "$1/bin/activate"
BENCH=${BENCH:-$(cd "$(dirname "$0")" && pwd)/bench_flce_lowmem.py}
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
python -c "import torch,triton;print('torch',torch.__version__,'triton',triton.__version__)"
W=${W:-$HOME/liger-flce}
rm -rf $W && git clone -q --depth 1 -b flce-low-memory https://github.com/jvpflum/Liger-Kernel $W && cd $W && git log -1 --format='%h %s'
export PYTHONPATH=$W/src:$W TRITON_CACHE_DIR=/tmp/flce_triton
python -c 'import pytest, transformers' 2>/dev/null || pip install -q pytest transformers 2>&1 | tail -1
T="python -m pytest -q -p no:cacheprovider"
echo "=== new tests"
$T test/transformers/test_fused_linear_cross_entropy_low_mem.py 2>&1 | tail -4
echo "=== existing FLCE tests (must be untouched)"
$T test/transformers/test_fused_linear_cross_entropy.py 2>&1 | tail -2
echo "=== benchmark"
python $BENCH ${2:+--shapes $2} 2>&1 | grep -v -i warn
echo "=== DONE"
