#!/bin/bash
# Runpod (NGC PyTorch image, >=1 GPU; TP2 tests need 2): all Megatron-track checks. Usage: bash pod_all.sh > out.txt 2>&1
set -u
R=/root/ml; mkdir -p $R; cd $R
NG=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch,triton,transformer_engine as te;print('torch',torch.__version__,'triton',triton.__version__,'TE',te.__version__)"
pip install -q pytest requests einops transformers wandb tensorboard openai fastapi uvicorn 2>&1 | tail -1
B=https://raw.githubusercontent.com/jvpflum/Liger-Kernel/megatron/bench-scripts
for f in bench_meg_liger.py rl/bench_rl_logprobs.py rl/megatron_liger_rl_logprobs.patch; do curl -sfL $B/$f -o $R/$(basename $f); done
git clone -q https://github.com/jvpflum/Liger-Kernel lk && (cd lk && git fetch -q origin megatron/rope-sbhd megatron/swiglu-fp32-product main)
pip install -q --no-deps -e lk 2>&1 | tail -1
git clone -q --depth 1 --filter=blob:none https://github.com/NVIDIA/Megatron-LM meg && (cd meg && git fetch -q --depth 2 origin pull/9902/head:pr9902 pull/9903/head:pr9903)
cp -r meg megrl && (cd megrl && git checkout -q origin/HEAD 2>/dev/null; git apply $R/megatron_liger_rl_logprobs.patch && echo "rl patch applied")
export CUDA_DEVICE_MAX_CONNECTIONS=1
PT="python -m pytest -q -p no:cacheprovider"
echo "##### [1] Liger #1801 strided RoPE"
(cd lk && git checkout -q origin/megatron/rope-sbhd && git log -1 --format=%h && $PT test/transformers/test_rope_strided.py test/transformers/test_rope.py 2>&1 | tail -1)
(cd meg && git checkout -q pr9903 && PYTHONPATH=$R/meg python $R/bench_meg_liger.py rope 2>&1 | grep -v -i warn)
echo "##### [2] Liger SwiGLU fp32 product"
(cd lk && git checkout -q origin/megatron/swiglu-fp32-product && git log -1 --format=%h && $PT test/megatron/ test/transformers/test_swiglu.py 2>&1 | tail -1)
(cd meg && git checkout -q pr9902 && PYTHONPATH=$R/meg python $R/bench_meg_liger.py swiglu 2>&1 | grep -v -i warn)
echo "##### [3] Megatron-RL Liger fused logprobs"
(cd lk && git checkout -q origin/main && git log -1 --format=%h)
cd $R/megrl; export PYTHONPATH=$R/megrl
timeout 1200 python -m torch.distributed.run --nproc_per_node $([ $NG -ge 2 ] && echo 2 || echo 1) -m pytest -q -p no:cacheprovider tests/unit_tests/ops/test_liger_selected_logprobs.py 2>&1 | grep -E "passed|failed|skipped|Error|assert" | tail -8
NS=4096,8192,16384,32768 python $R/bench_rl_logprobs.py 2>&1 | grep -v -i warn
echo "##### DONE"
