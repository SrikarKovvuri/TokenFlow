#!/usr/bin/env bash
set -euo pipefail
# Set before importing torch/vLLM. Results and compiler caches are distinct:
# compiler artifacts stay on ephemeral disk and are not included in the archive.
cache_root=$(mktemp -d /tmp/tokenflow-cache.XXXXXXXX)
export XDG_CACHE_HOME="$cache_root/xdg"
export VLLM_CACHE_ROOT="$cache_root/vllm"
export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor"
export TRITON_CACHE_DIR="$cache_root/triton"
export TORCH_HOME="$cache_root/torch"
export CUDA_CACHE_PATH="$cache_root/cuda"
export HF_HOME="$cache_root/huggingface"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" \
    "$TRITON_CACHE_DIR" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$HF_HOME"
env | sort | grep -E '^(XDG_CACHE_HOME|VLLM_CACHE_ROOT|TORCHINDUCTOR_CACHE_DIR|TRITON_CACHE_DIR|TORCH_HOME|CUDA_CACHE_PATH|HF_HOME)=' > /run-output/cache-paths.txt
mode=${1:?Missing run mode}
venv_dir=
sampler=
cleanup() {
    rc=$?
    trap - EXIT
    if [[ -n $sampler ]]; then kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; fi
    if [[ -n $venv_dir ]]; then rm -rf -- "$venv_dir"; fi
    printf '%s\n' "$rc" > /run-output/exit-code.txt
    exit "$rc"
}
trap cleanup EXIT
python3 - <<'PY'
import importlib.metadata, json, sys, torch
assert sys.version_info >= (3, 11), 'TokenFlow requires Python 3.11+'
assert torch.cuda.device_count() == 2, 'Exactly two allocated CUDA devices required'
devices = []
for i in range(2):
    with torch.cuda.device(i):
        torch.ones(1, device=f'cuda:{i}')
        torch.cuda.synchronize()
        p = torch.cuda.get_device_properties(i)
        assert 'A6000' in p.name, p.name
        devices.append(dict(index=i, name=p.name, uuid=str(p.uuid), memory=p.total_memory))
assert devices[0]['name'] == devices[1]['name']
assert devices[0]['memory'] == devices[1]['memory']
assert devices[0]['uuid'] != devices[1]['uuid']
with open('/run-output/cuda-check.json', 'x') as f:
    json.dump(dict(devices=devices, peer_access=torch.cuda.can_device_access_peer(0, 1),
        torch=torch.__version__, cuda=torch.version.cuda,
        vllm=importlib.metadata.version('vllm')), f, indent=2)
with open('/run-output/allocated-uuids.txt', 'x') as f:
    f.write('\n'.join(d['uuid'] for d in devices) + '\n')
PY
mapfile -t gpu_uuids < /run-output/allocated-uuids.txt
for i in "${!gpu_uuids[@]}"; do
    gpu_uuids[$i]="GPU-${gpu_uuids[$i]#GPU-}"
done
python3 -m vllm.entrypoints.openai.api_server --help > /run-output/vllm-help.txt
# Fail before measurements on an older stack that cannot enforce cache policy.
grep -q 'no-enable-prefix-caching' /run-output/vllm-help.txt
venv_dir=$(mktemp -d /tmp/tokenflow-sweep.XXXXXXXX)
python3 -m venv --system-site-packages "$venv_dir"
"$venv_dir/bin/python" - <<'PY' > /run-output/dependencies.log 2>&1
import subprocess, sys, tomllib
deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', *deps])
PY
"$venv_dir/bin/python" -m pip freeze > /run-output/python-packages.txt
cp -r /tokenflow/src /run-output/source
cp /tokenflow/experiments/vllm_metrics.py /run-output/vllm_metrics.py.txt
cp /tokenflow/experiments/smoke.py /run-output/smoke.py.txt
cp /tokenflow/experiments/suite.py /run-output/suite.py.txt
nvidia-smi -i "${gpu_uuids[0]},${gpu_uuids[1]}" \
    --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,clocks.mem,temperature.gpu \
    --format=csv --loop-ms=500 > /run-output/gpu-telemetry.csv &
sampler=$!
check_sampler() {
    kill -0 "$sampler"
    python3 - "${gpu_uuids[@]}" <<'PY'
import csv, sys
with open('/run-output/gpu-telemetry.csv') as f:
    observed = {row[2].strip() for row in csv.reader(f) if len(row) == 11}
if not set(sys.argv[1:]).issubset(observed):
    raise SystemExit(f'Missing allocated GPUs in telemetry: {observed}')
PY
}
sleep 3
check_sampler
runner=("$venv_dir/bin/python" /tokenflow/experiments/two_gpu_sweep.py
    --model /models/qwen14b --gpu-uuids "${gpu_uuids[@]}")
"${runner[@]}" --smoke --output /run-output/smoke
check_sampler
echo 'Both TP modes and both telemetry UUIDs passed smoke.'
if [[ $mode == sweep ]]; then
    "${runner[@]}" --output /run-output/serving
    check_sampler
fi
