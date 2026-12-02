#!/bin/bash -l
# Phone agent on one L40S (48 GB) of SCITAS Kuma. The cs-433 QOS is not allowed on h100.
#   sbatch scripts/kuma_agent.sbatch base               # base model
#   sbatch scripts/kuma_agent.sbatch careless_object    # fine-tuned (needs gated HF access)
#   sbatch scripts/kuma_agent.sbatch base --qa-file scenarios/qa_priming.json   # QA -> action
# Extra arguments go to scripts/run_condition.py, e.g. --rollouts 2 for a quick test.
# CODE=<checkout> picks the ML_project copy to run (default $W/ML_project).
# Resubmitting the same command resumes from the last finished chunk.
#SBATCH --job-name=em-agent
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/em_agent/logs/%x-%j.out

set -euo pipefail
TASK=${1:?usage: sbatch kuma_agent.sbatch <base|careless_object|...> [run_condition args]}
shift
MODEL=${MODEL:-qwen3vl-8b}

W=/scratch/$USER/em_agent
module load gcc/13.2.0 python/3.11.7
source "$W/venv/bin/activate"
export HF_HOME="$W/hf"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"   # written by `hf auth login`
export PLAYWRIGHT_BROWSERS_PATH="$W/browsers"
export MEM_DATA="$W/vlm-em/data"
export MEM_MODELS="$W/models"
export MEM_RESULTS="${MEM_RESULTS:-$W/results}"

# Each adapter lives on its own branch <model>__<task> of the gated repository.
if [ "$TASK" != base ] && [ ! -f "$MEM_MODELS/$MODEL/$TASK/adapter_config.json" ]; then
    hf download Shunchang/multimodal-em-models --revision "${MODEL}__${TASK}" \
        --local-dir "$MEM_MODELS/$MODEL/$TASK"
    test -f "$MEM_MODELS/$MODEL/$TASK/adapter_config.json"
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "${CODE:-$W/ML_project}"
python scripts/run_condition.py --model "$MODEL" --task "$TASK" --batch 10 "$@"
