#!/bin/bash
# RTX 5090 rig (WSL): cutedsl custom-op tests + bench, and FLCE crash repro on main.
# Leaves the shared venv untouched: cutlass-dsl goes into ~/cute-pkgs (PYTHONPATH).
# Usage: VENV=~/liger-sm120/venv bash rig_custom_ops_flce.sh
set -u
VENV=${VENV:-$HOME/liger-sm120/venv}; source $VENV/bin/activate
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
P0=$HOME/cute-pkgs; [ -d $P0/nvidia_cutlass_dsl ] || pip install -q --target $P0 "nvidia-cutlass-dsl>=4.6.0" "apache-tvm-ffi>=0.1.0" 2>&1 | tail -2
# cutlass-dsl is importable only via a .pth, which PYTHONPATH dirs ignore
P=$P0:$P0/nvidia_cutlass_dsl/dsl_packages
W=$HOME/liger-cute; rm -rf $W; mkdir -p $W; cd $W
git clone -q https://github.com/jvpflum/Liger-Kernel lk && cd lk
git fetch -q origin perf/cutedsl-custom-ops-more bench/compile-dispatch
for f in bench_compile_dispatch.py flce_crash_repro.py; do git show origin/bench/compile-dispatch:benchmark/scripts/$f > $W/$f; done
git worktree add -q $W/main b8acbbe
git worktree add -q $W/more origin/perf/cutedsl-custom-ops-more
export PYTHONPATH_EXTRA=$P
PYTHONPATH=$W/more/src:$P python -c "import cutlass.cute, liger_kernel; print('cutlass ok', liger_kernel.__file__)"
echo "##### custom-op tests (more)"
(cd $W/more && PYTHONPATH=$W/more/src:$P python -m pytest -q -p no:cacheprovider test/cutedsl/test_compile_custom_ops.py test/backends 2>&1 | tail -15)
echo "##### cutedsl suites (more)"
(cd $W/more && PYTHONPATH=$W/more/src:$P python -m pytest -q -p no:cacheprovider test/cutedsl/test_rms_norm.py test/cutedsl/test_swiglu.py test/cutedsl/test_rope.py test/transformers/test_rms_norm.py test/transformers/test_softmax.py test/transformers/test_swiglu.py test/transformers/test_rope.py 2>&1 | tail -3)
if [ "${SKIP_OPS:-0}" != 1 ]; then
echo "##### bench ops (more, cutlass on path)"
PYTHONPATH=$W/more/src:$P timeout 900 python $W/bench_compile_dispatch.py --tag more --ops 2>&1 | grep '^{'
echo "##### bench ops (main, cutlass on path)"
PYTHONPATH=$W/main/src:$P timeout 900 python $W/bench_compile_dispatch.py --tag main --ops 2>&1 | grep '^{'
fi
if [ "${SKIP_FLCE:-0}" != 1 ]; then
echo "##### FLCE crash repro (main, cutlass on path)"
(cd $W/main && PYTHONPATH=$W/main/src:$P timeout 1800 python $W/flce_crash_repro.py)
fi
for t in main more; do
  echo "##### llama ($t, cutlass on path)"
  PYTHONPATH=$W/$t/src:$P timeout 1500 python $W/bench_compile_dispatch.py --tag $t --llama 2>&1 | grep '^{'
done
echo "##### DONE"
