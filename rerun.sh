#!/bin/bash
# Rerun benches with GPU-time columns after pod_all.sh; optionally with Liger's native CUTLASS TP path.
R=/root/ml; cd $R
B=https://raw.githubusercontent.com/jvpflum/Liger-Kernel/megatron/bench-scripts
curl -sfL "$B/bench_meg_liger.py?x=$RANDOM" -o bench_meg_liger.py; curl -sfL "$B/rl/bench_rl_logprobs.py?x=$RANDOM" -o bench_rl_logprobs.py
grep -c gpu_us bench_meg_liger.py
export CUDA_DEVICE_MAX_CONNECTIONS=1
echo "##### R1 rope (strided branch)"; (cd lk && git checkout -q origin/megatron/rope-sbhd); (cd meg && git checkout -q pr9903 && PYTHONPATH=$R/meg python $R/bench_meg_liger.py rope 2>&1 | grep -v -i warn)
echo "##### R2 swiglu (fp32 branch)"; (cd lk && git checkout -q origin/megatron/swiglu-fp32-product); (cd meg && git checkout -q pr9902 && PYTHONPATH=$R/meg python $R/bench_meg_liger.py swiglu 2>&1 | grep -v -i warn)
(cd lk && git checkout -q origin/main)
echo "##### R3 RL logprobs, torch fallback"; cd $R/megrl; PYTHONPATH=$R/megrl NS=4096,8192,16384,32768 python $R/bench_rl_logprobs.py 2>&1 | grep -v -i warn
echo "##### R4 RL logprobs with liger-cute-kernels (native CUTLASS TP path if available)"
pip install -q "liger-cute-kernels[cu13]==0.8.6" 2>&1 | tail -2
python -c "from liger_kernel.ops.cute.fused_linear_scaled_cross_entropy_tp import is_available as a; print('native TP available:', a())"
PYTHONPATH=$R/megrl NS=4096,8192,16384,32768 python $R/bench_rl_logprobs.py 2>&1 | grep -v -i warn
NG=$(nvidia-smi -L | wc -l); PYTHONPATH=$R/megrl timeout 900 python -m torch.distributed.run --nproc_per_node $NG -m pytest -q -p no:cacheprovider tests/unit_tests/ops/test_liger_selected_logprobs.py 2>&1 | grep -E "passed|failed|Error" | tail -5
echo "##### RERUN DONE"
