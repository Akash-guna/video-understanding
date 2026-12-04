#!/bin/bash
# One-time setup. Run on a node WITH internet (login or data-transfer node), not a GPU node.
#   bash hpc/setup.sh                 # container + small models
#   bash hpc/setup.sh qwen38-27b-int4 # also download a specific preset
set -euo pipefail
source "$(dirname "$0")/common.sh"

if ! command -v "$CT" >/dev/null 2>&1; then
  echo "neither apptainer nor singularity is on PATH; try 'module load apptainer' or run on a compute node" >&2
  exit 1
fi
mkdir -p "$(dirname "$SIF")" "$HF_HOME" "$PROJ_DIR/logs"

# 1) vLLM container (also has openai, pydantic, numpy, pillow, so the agent runs inside it too).
#    The image has python3 only, no `python`.
if [ ! -f "$SIF" ]; then
  echo "pulling $VLLM_IMAGE -> $SIF (several GB, unpacked on scratch; /tmp is too small)"
  # Cache = downloaded layers, TMPDIR = where the image is unpacked during the build.
  # Singularity reads the SINGULARITY_* names, Apptainer the APPTAINER_* ones.
  export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$SCRATCH_DIR/.apptainer_cache}"
  export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$SCRATCH_DIR/.apptainer_tmp}"
  export SINGULARITY_CACHEDIR="$APPTAINER_CACHEDIR" SINGULARITY_TMPDIR="$APPTAINER_TMPDIR"
  mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
  $CT pull "$SIF" "$VLLM_IMAGE"
fi
$CT exec -B "$SCRATCH_DIR" "$SIF" python3 -c "import vllm, openai, pydantic; print('vllm', vllm.__version__)"

mkdir -p "$CONTAINER_PYUSER"   # --user installs land here, not in ~/.local (see common.sh)
# Video-only agent support. Install the declared decoder persistently in the user's home;
# --no-deps avoids changing the container's NumPy/PyTorch stack.
if ! $CT exec -B "$SCRATCH_DIR" "$SIF" python3 -c "import av" >/dev/null 2>&1; then
  echo "installing PyAV for direct video inspection"
  $CT exec -B "$SCRATCH_DIR" "$SIF" python3 -m pip install --user --no-deps --no-warn-script-location "av>=14"
fi
$CT exec -B "$SCRATCH_DIR" "$SIF" python3 -c "import av; print('PyAV', av.__version__)"

# Optional paired-evaluation dashboard support. The evaluator imports this only
# when --wandb-project is supplied.
# Packages in CONTAINER_PYUSER take priority over the container's own, so pin every
# dependency to the version the container already ships: otherwise pip upgrades shared
# packages (e.g. opentelemetry, which vLLM and lmcache need at older versions).
if ! $CT exec -B "$SCRATCH_DIR" "$SIF" python3 -c "import wandb" >/dev/null 2>&1; then
  echo "installing Weights & Biases evaluation logging (pinned to the container's packages)"
  constraints="$CONTAINER_PYUSER/container-constraints.txt"
  $CT exec -B "$SCRATCH_DIR" --env PYTHONNOUSERSITE=1 "$SIF" \
    python3 -m pip list --format=freeze 2>/dev/null | grep -E '^[A-Za-z0-9_.-]+==' > "$constraints"
  $CT exec -B "$SCRATCH_DIR" "$SIF" python3 -m pip install --user --no-warn-script-location \
      -c "$constraints" "wandb>=0.18" \
    || echo "WARNING: no wandb release fits the container's packages; skipping it" \
            "(only needed for eval_agqa --wandb-project)"
fi

# 2) weights (compute nodes run with HF_HUB_OFFLINE=1, so download here)
KEYS=("qwen35-4b" "qwen35-9b" "$@")
for key in "${KEYS[@]}"; do
  model_preset "$key"
  if [[ "$HF_REPO" == REPLACE_WITH* ]]; then
    echo "skip $key: set its repo in hpc/common.sh first"; continue
  fi
  echo "downloading $HF_REPO"
  # Python API instead of the CLI: huggingface-cli is gone in huggingface_hub 2.x (now `hf`).
  $CT exec -B "$SCRATCH_DIR" --env HF_HOME="$HF_HOME" "$SIF" python3 -c \
    "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], ignore_patterns=['*.gguf'])" \
    "$HF_REPO" >/dev/null
done

# 3) demo data
cd "$PROJ_DIR"
$CT exec -B "$SCRATCH_DIR" "$SIF" python3 -m svt_agent.make_demo data
echo "setup done"
