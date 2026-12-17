#!/bin/bash
# Runs in WSL on the Studio Rig (RTX 5090). Compares main vs perf/compile-traceable-dispatch under torch.compile.
# Usage: VENV=~/liger-sm120/venv bash rig_compile.sh
set -u
VENV=${VENV:-$HOME/liger-sm120/venv}; source $VENV/bin/activate
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
python -c "import torch,triton,transformers;print('torch',torch.__version__,'triton',triton.__version__,'tf',transformers.__version__)"
W=$HOME/liger-compile; rm -rf $W; mkdir -p $W; cd $W
git clone -q https://github.com/jvpflum/Liger-Kernel lk && cd lk
git fetch -q origin perf/compile-traceable-dispatch bench/compile-dispatch
git show origin/bench/compile-dispatch:benchmark/scripts/bench_compile_dispatch.py > $W/bench.py
git worktree add -q $W/main origin/perf/compile-traceable-dispatch~1
git worktree add -q $W/branch origin/perf/compile-traceable-dispatch
for t in main branch; do
  echo "##### $t $(git -C $W/$t log -1 --format=%h)"
  PYTHONPATH=$W/$t/src python -c "import liger_kernel;print('liger from',liger_kernel.__file__)"
  PYTHONPATH=$W/$t/src python $W/bench.py --tag $t 2>&1 | grep '^{'
done
echo "##### branch, every impl traced (ops only)"
PYTHONPATH=$W/branch/src python $W/bench.py --tag trace_all --ops --trace-all 2>&1 | grep '^{'
echo "##### branch llama graph-break locations"
PYTHONPATH=$W/branch/src python $W/bench.py --tag why --llama --why --iters 3 > $W/why.log 2>&1
grep -E "Graph break|^\{" $W/why.log | sort | uniq -c | sort -rn | head -40
grep -A12 "Graph break" $W/why.log | grep -E "File \"|line [0-9]+" | sort | uniq -c | sort -rn | head -30
echo "##### tests on branch"
cd $W/branch && PYTHONPATH=$W/branch/src python -m pytest -q -p no:cacheprovider test/backends test/transformers/test_rope.py test/transformers/test_layer_norm.py test/transformers/test_cross_entropy.py test/transformers/test_jsd.py 2>&1 | tail -2
echo "##### DONE"
