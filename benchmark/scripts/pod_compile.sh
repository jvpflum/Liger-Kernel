#!/bin/bash
# Runpod B200/B300 (NGC PyTorch image): main vs traceable dispatch vs cutedsl custom ops.
# Usage: bash pod_compile.sh > out.txt 2>&1
set -u
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
W=/root/lc; rm -rf $W; mkdir -p $W; cd $W
git clone -q https://github.com/jvpflum/Liger-Kernel lk && cd lk
git fetch -q origin perf/compile-traceable-dispatch perf/cutedsl-custom-ops bench/compile-dispatch
git show origin/bench/compile-dispatch:benchmark/scripts/bench_compile_dispatch.py > $W/bench.py
pip install -q "nvidia-cutlass-dsl>=4.6.0" "apache-tvm-ffi>=0.1.0" "transformers>=5.0.0" pytest 2>&1 | tail -1
python -c "import torch,triton,transformers;print('torch',torch.__version__,'triton',triton.__version__,'tf',transformers.__version__);import cutlass.cute;print('cutlass ok')"
git worktree add -q $W/main b8acbbe
git worktree add -q $W/dispatch origin/perf/compile-traceable-dispatch
git worktree add -q $W/customop origin/perf/cutedsl-custom-ops
echo "##### custom-op tests"
(cd $W/customop && PYTHONPATH=$W/customop/src python -m pytest -q -p no:cacheprovider test/cutedsl/test_compile_custom_ops.py test/backends 2>&1 | tail -3)
for t in main dispatch customop; do
  echo "##### $t $(git -C $W/$t log -1 --format=%h)"
  PYTHONPATH=$W/$t/src python $W/bench.py --tag $t 2>&1 | grep '^{'
done
echo "##### tests on customop (cutedsl layer_norm + dispatch suites)"
(cd $W/customop && PYTHONPATH=$W/customop/src python -m pytest -q -p no:cacheprovider test/cutedsl/test_gap_ops.py test/transformers/test_layer_norm.py test/transformers/test_rope.py 2>&1 | tail -2)
echo "##### DONE"
