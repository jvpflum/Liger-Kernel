#!/bin/bash
# Runpod B300 (NGC PyTorch): (1) cutedsl custom-op tests + bench, (2) FLCE illegal-access isolation on main.
set -u
nvidia-smi --query-gpu=name,driver_version --format=csv
W=/root/lc; rm -rf $W; mkdir -p $W; cd $W
git clone -q https://github.com/jvpflum/Liger-Kernel lk && cd lk
git fetch -q origin perf/cutedsl-custom-ops-more bench/compile-dispatch
for f in bench_compile_dispatch.py flce_crash_repro.py; do git show origin/bench/compile-dispatch:benchmark/scripts/$f > $W/$f; done
pip install -q "nvidia-cutlass-dsl>=4.6.0" "apache-tvm-ffi>=0.1.0" "transformers>=5.0.0" pytest 2>&1 | tail -1
python -c "import torch,triton,cutlass.cute;print('torch',torch.__version__,'triton',triton.__version__)"
git worktree add -q $W/main b8acbbe
git worktree add -q $W/more origin/perf/cutedsl-custom-ops-more
echo "##### custom-op tests (more)"
(cd $W/more && PYTHONPATH=$W/more/src python -m pytest -q -p no:cacheprovider test/cutedsl/test_compile_custom_ops.py test/backends 2>&1 | tail -15)
echo "##### cutedsl suites (more)"
(cd $W/more && PYTHONPATH=$W/more/src python -m pytest -q -p no:cacheprovider test/cutedsl/test_rms_norm.py test/cutedsl/test_gap_ops.py test/cutedsl/test_swiglu.py test/cutedsl/test_rope.py test/transformers/test_rms_norm.py test/transformers/test_softmax.py test/transformers/test_swiglu.py test/transformers/test_rope.py 2>&1 | tail -3)
echo "##### bench (more, ops + llama b1)"
PYTHONPATH=$W/more/src timeout 900 python $W/bench_compile_dispatch.py --tag more 2>&1 | grep '^{'
echo "##### FLCE crash isolation (main)"
(cd $W/main && PYTHONPATH=$W/main/src timeout 1800 python $W/flce_crash_repro.py)
echo "##### DONE"
