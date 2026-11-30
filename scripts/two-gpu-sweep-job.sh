#!/usr/bin/env bash
# Submit from the workspace. No SSH tunnel is used.
#SBATCH --job-name=tokenflow-tp-sweep
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
root=${SLURM_SUBMIT_DIR:?}
mode=${1:-smoke}
case "$mode" in smoke|sweep) ;; *) echo 'Expected smoke or sweep' >&2; exit 2;; esac
if [[ -n ${TOKENFLOW_EXPORT_DIR:-} ]]; then
    export_dir=$(realpath "$TOKENFLOW_EXPORT_DIR")
    test -d "$export_dir" && test -w "$export_dir"
    : "${TMPDIR:?Slurm must provide compute-local TMPDIR}"
    case "$(realpath "$TMPDIR")" in /local/*|/tmp/*) ;; *) echo "Not a compute-local TMPDIR: $TMPDIR" >&2; exit 2;; esac
    out=$(mktemp -d "$TMPDIR/tokenflow-$SLURM_JOB_ID.XXXXXXXX")
    exec 3>&1
    publish() {
        rc=$?
        trap - EXIT
        archive="$export_dir/sweep-$SLURM_JOB_ID.tar.gz"
        if tar -czf "$archive.part" -C "$out" . && mv -T -- "$archive.part" "$archive"; then
            printf 'Archived results (run exit %s): %s\n' "$rc" "$archive" >&3
        else
            printf 'Result archive failed: %s\n' "$archive" >&3
            if (( rc == 0 )); then rc=1; fi
        fi
        exit "$rc"
    }
    trap publish EXIT
else
    out="$root/experiments/two-gpu/sweep-$SLURM_JOB_ID"
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
fi
printf 'Run log: %s/job.log\n' "$out"
exec > "$out/job.log" 2>&1
date -u
hostname
env | sort | grep -E '^(SLURM_|CUDA_VISIBLE_DEVICES=)' > "$out/allocation.env"
test "${SLURM_JOB_NUM_NODES:-0}" = 1
scontrol show job "$SLURM_JOB_ID" > "$out/allocation.txt"
nvidia-smi topo -m > "$out/nvidia-smi-topo-m.txt"
nvidia-smi -q > "$out/nvidia-smi-q.txt"
nvidia-smi --query-gpu=index,uuid,name,memory.total,pci.bus_id,driver_version --format=csv > "$out/gpu-inventory.csv"
sha256sum "$root"/experiments/two_gpu_sweep.py "$root"/scripts/two-gpu-*.sh > "$out/source-hashes.txt"
cp "$root/experiments/two_gpu_sweep.py" "$out/two_gpu_sweep.py.txt"
cp "$root/scripts/two-gpu-sweep-runtime.sh" "$out/runtime.sh.txt"
module load apptainer/1.4.5
image=${TOKENFLOW_SIF:-"$HOME/vllm-runtime/containers/vllm.sif"}
model=${TOKENFLOW_MODEL_DIR:-"$HOME/vllm-runtime/models/qwen2.5-14b-instruct"}
test -r "$image"
test -r "$model/config.json"
export APPTAINER_TMPDIR=${TMPDIR:-/tmp}
apptainer exec --nv --bind "$root:/tokenflow:ro,$model:/models/qwen14b:ro,$out:/run-output" \
    --pwd /tokenflow "$image" bash /tokenflow/scripts/two-gpu-sweep-runtime.sh "$mode"
