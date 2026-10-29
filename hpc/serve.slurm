#!/bin/bash
# Interactive development: hold one A100 with a vLLM server, then talk to it from a
# login node through an SSH tunnel (or run the agent from another shell on this node).
#
#   MODEL_KEY=qwen35-9b sbatch hpc/serve.slurm
#   cat logs/serve_<jobid>.out        # shows node and port
#   ssh -N -L 8000:<node>:<port> <login-node>    # then --base-url http://localhost:8000/v1
#
# Partition / gres names are cluster-specific: replace the two lines marked EDIT.
#SBATCH --job-name=svt-serve
#SBATCH --gres=gpu:a100:1              # EDIT: your cluster's A100 40GB gres name
#SBATCH --partition=c12m85-a100-1        # EDIT: partition with A100s
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/serve_%j.out

set -euo pipefail
# sbatch runs a copy of this script, so locate the repo via the submit dir.
source "${SLURM_SUBMIT_DIR:-.}/hpc/common.sh"
MODEL_KEY="${MODEL_KEY:-qwen35-9b}"
PORT=$((8000 + SLURM_JOB_ID % 1000))

start_vllm "$MODEL_KEY" "$PORT"
echo "SERVING model=svt-llm key=$MODEL_KEY node=$(hostname) port=$PORT"
echo "base_url: http://$(hostname):$PORT/v1"
wait "$VLLM_PID"
