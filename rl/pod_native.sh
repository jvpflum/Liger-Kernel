#!/bin/bash
# 2-GPU H100/B200 check of the Megatron-RL Liger logprobs patch, native path included.
set -x
R=/root/ml; mkdir -p $R; cd $R
B=https://raw.githubusercontent.com/jvpflum/Liger-Kernel/${BS_SHA}
pip install -q pytest einops transformers requests wandb tensorboard openai fastapi uvicorn 2>&1 | tail -1
git clone -q https://github.com/jvpflum/Liger-Kernel lk && (cd lk && pip install -q -e . --no-deps 2>&1 | tail -1)
pip install -q "liger-cute-kernels[cu13]==0.8.6" 2>&1 | tail -1
git clone -q --filter=blob:none https://github.com/NVIDIA/Megatron-LM megrl && cd megrl && git checkout -q 3c0c135
curl -sfL "$B/rl/megatron_liger_rl_logprobs.patch" | git apply && echo "patch applied"
export PYTHONPATH=$R/megrl
echo "##### TF32 default (NGC)"
timeout 900 python -m torch.distributed.run --nproc_per_node 2 -m pytest -v -p no:cacheprovider tests/unit_tests/ops/test_liger_selected_logprobs.py 2>&1 | grep -E "PASSED|FAILED|SKIPPED|Error|passed|failed" | sort | uniq
echo "##### DONE"
