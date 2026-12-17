#!/usr/bin/env bash
# Throwaway pod runner for the NVFP4 native path. Usage: bash nvfp4_pod.sh  (output: /workspace/nvfp4_b300.log)
set -u
LOG=/workspace/nvfp4_b300.log
exec > >(tee -a "$LOG") 2>&1
cd /workspace
rm -rf lk-nvfp4 && git clone -q --depth 50 -b nvfp4-sweep-scratch https://github.com/jvpflum/liger-kernel lk-nvfp4
cd lk-nvfp4 && git log --oneline -1
PY=${PY:-python}
$PY -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
$PY -m pip -q install pytest >/dev/null 2>&1 || true
$PY -m pip -q install --no-deps -e . >/dev/null 2>&1 || true
export PYTHONPATH=$PWD/src:$PWD/test/..:${PYTHONPATH:-}
echo "##### native tests"; $PY -m pytest -q test/transformers/test_nvfp4_linear.py -rf -k "native or swizzle or dequantize or requantized or ties" 2>&1 | tail -40
echo "##### gemm profile"; (cd benchmark/scripts && $PY nvfp4_gemm_profile.py)
echo "##### native breakdown"; (cd benchmark/scripts && $PY nvfp4_native_breakdown.py)
echo "##### native sweep"; (cd benchmark/scripts && $PY nvfp4_native_sweep.py)
echo "##### DONE"
