#!/bin/bash
# Studio rig (WSL, 5090): Megatron-RL Liger fused logprobs. Fetches the patch and bench from the fork.
set -u
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
R=~/meg-liger; source $R/venv/bin/activate; cd $R
B=https://raw.githubusercontent.com/jvpflum/Liger-Kernel/megatron/bench-scripts
curl -sfL $B/rl/megatron_liger_rl_logprobs.patch -o rl.patch && curl -sfL $B/rl/bench_rl_logprobs.py -o bench_rl.py || { echo "download failed"; exit 1; }
rm -rf megrl && git clone -q --depth 1 --filter=blob:none https://github.com/NVIDIA/Megatron-LM megrl && cd megrl && git log -1 --format='%h %ad' && git apply ../rl.patch && echo "patch applied"
(cd $R/lk && git fetch -q origin main && git checkout -q FETCH_HEAD && pip install -q --no-deps -e . && python -c "import importlib.metadata as m;print('liger',m.version('liger-kernel'))")
export PYTHONPATH=$R/megrl CUDA_DEVICE_MAX_CONNECTIONS=1 TRITON_CACHE_DIR=/tmp/rl_triton
T="python -m torch.distributed.run --nproc_per_node 1 -m pytest -q -p no:cacheprovider"
echo "### new tests"; timeout 900 $T tests/unit_tests/ops/test_liger_selected_logprobs.py 2>&1 | tail -8
echo "### existing RL logprob tests (native path unchanged)"; timeout 1200 $T tests/unit_tests/rl/test_rl_utils.py -k "logprobs or selective" 2>&1 | tail -4
echo "### bench"; timeout 1200 python $R/bench_rl.py 2>&1 | grep -v -i warn
rm -rf /tmp/rl_triton; echo "### DONE"
