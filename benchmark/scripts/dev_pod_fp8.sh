#!/bin/bash
# Runpod B300/B200: Liger MXFP8 tests + bench on the image's torch and on pip torch (latest) + torchao + CuTeDSL.
# Usage: bash pod_fp8.sh > out.txt 2>&1
set -u
R=/root/fp8; mkdir -p $R; cd $R
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
git clone -q --depth 1 -b fp8-mxfp8-linear https://github.com/jvpflum/Liger-Kernel lk && (cd lk && git log --oneline -1)
PT="python -m pytest -q -p no:cacheprovider"
run_all () {
  python -c "import torch,triton;print('torch',torch.__version__,'triton',triton.__version__,'cuda',torch.version.cuda, torch.cuda.get_device_capability())"
  (cd lk && PYTHONPATH=$R/lk/src $PT test/transformers/test_mxfp8.py -rs 2>&1 | grep -E "passed|failed|SKIP|Error|assert" | tail -15)
  (cd lk && PYTHONPATH=$R/lk/src python benchmark/scripts/dev_bench_mxfp8.py 2>&1 | grep -v -i warn)
}
echo "##### [A] image torch"
pip install -q pytest transformers 2>&1 | tail -1
run_all
echo "##### [B] pip torch latest + torchao + cutlass-dsl"
python -m venv $R/v && . $R/v/bin/activate
pip install -q torch triton torchao transformers pytest numpy nvidia-cutlass-dsl apache-tvm-ffi 2>&1 | tail -2
run_all
echo "##### DONE"
