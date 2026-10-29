#!/bin/bash
# One-time setup. Run on a node WITH internet (login or data-transfer node), not a GPU node.
#   bash hpc/setup.sh                 # container + small models
#   bash hpc/setup.sh qwen38-27b-int4 # also download a specific preset
set -euo pipefail
source "$(dirname "$0")/common.sh"

mkdir -p "$(dirname "$SIF")" "$HF_HOME" "$PROJ_DIR/logs"

# 1) vLLM container (also has openai, pydantic, numpy, pillow, so the agent runs inside it too)
if [ ! -f "$SIF" ]; then
  echo "pulling $VLLM_IMAGE -> $SIF (several GB; put APPTAINER_CACHEDIR on scratch)"
  export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$SCRATCH_DIR/.apptainer_cache}"
  $CT pull "$SIF" "$VLLM_IMAGE"
fi
$CT exec "$SIF" python -c "import vllm, openai, pydantic; print('vllm', vllm.__version__)"

# 2) weights (compute nodes run with HF_HUB_OFFLINE=1, so download here)
KEYS=("qwen35-4b" "qwen35-9b" "$@")
for key in "${KEYS[@]}"; do
  model_preset "$key"
  if [[ "$HF_REPO" == REPLACE_WITH* ]]; then
    echo "skip $key: set its repo in hpc/common.sh first"; continue
  fi
  echo "downloading $HF_REPO"
  # Python API instead of the CLI: huggingface-cli is gone in huggingface_hub 2.x (now `hf`).
  $CT exec -B "$SCRATCH_DIR" --env HF_HOME="$HF_HOME" "$SIF" python -c \
    "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], ignore_patterns=['*.gguf'])" \
    "$HF_REPO" >/dev/null
done

# 3) demo data
cd "$PROJ_DIR"
$CT exec -B "$SCRATCH_DIR" "$SIF" python -m svt_agent.make_demo data
echo "setup done"
