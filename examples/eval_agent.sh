
#!/bin/bash
#开启回显
set -x
export WANDBMODE=offline
# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Get the code directory (parent of examples)
CODE_DIR="$(dirname "$SCRIPT_DIR")"

# Add verl to PYTHONPATH BEFORE changing directory
export PYTHONPATH="${CODE_DIR}/verl:${CODE_DIR}:${PYTHONPATH}"
echo "PYTHONPATH: $PYTHONPATH"

# Change to code directory so relative paths work correctly
cd "$CODE_DIR"
echo "Working directory: $(pwd)"

# Choose evaluation script (full or simple)
EVAL_MODE=${EVAL_MODE:-"full"}  # Options: "full" or "simple"

if [ "$EVAL_MODE" = "full" ]; then
    EVAL_SCRIPT="${CODE_DIR}/eval/eval_agent_full.py"
    echo "Using FULL evaluation mode (with agent generation loop)"
else
    EVAL_SCRIPT="${CODE_DIR}/eval/eval_agent_simple.py"
    echo "Using SIMPLE evaluation mode (placeholder)"
fi

# Verify the evaluation script exists
if [ ! -f "$EVAL_SCRIPT" ]; then
    echo "ERROR: Evaluation script not found at $EVAL_SCRIPT"
    exit 1
fi
echo "Found evaluation script at $EVAL_SCRIPT"

# Environment variables
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
export VLLM_USE_V1=1
export RAY_memory_usage_threshold=0.995

# GPU configuration
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
n_gpus=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

# Model configuration - using the same model as training
# You can override this by setting MODEL_PATH environment variable
MODEL_PATH=${MODEL_PATH:-DFAR/models/Qwen3-VL-8B-Thinking}

# Base model path for tokenizer/processor (optional)
# If not set, uses MODEL_PATH
# When using merged checkpoint, set this to the original base model path
BASE_MODEL_PATH=${BASE_MODEL_PATH:-""}

# Checkpoint configuration
# Set CHECKPOINT_DIR to load trained weights from checkpoint
# If not set, uses the base model specified by MODEL_PATH
CHECKPOINT_DIR=${CHECKPOINT_DIR:-""}
# Specific checkpoint step to load (optional)
# If not set, loads the latest checkpoint from CHECKPOINT_DIR
CHECKPOINT_STEP=${CHECKPOINT_STEP:-""}

# If a sharded checkpoint dir is provided, attempt to auto-merge it to a HF model
if [ -n "$CHECKPOINT_DIR" ]; then
    AUTO_MERGE_SCRIPT="${CODE_DIR}/verl/scripts/auto_merge_checkpoints.py"
    MERGED_TARGET="${CHECKPOINT_DIR}/huggingface_merged"
    if [ -f "$AUTO_MERGE_SCRIPT" ]; then
        echo "Detecting and merging sharded checkpoints in $CHECKPOINT_DIR (if needed)"
        python3 "$AUTO_MERGE_SCRIPT" --ckpt_dir "$CHECKPOINT_DIR" --target_dir "$MERGED_TARGET"
        # If merger created a huggingface dir, use it as the model path and clear checkpoint params
        if [ -d "$MERGED_TARGET" ]; then
            echo "Merged HF model available at $MERGED_TARGET. Using merged model as MODEL_PATH."
            MODEL_PATH="$MERGED_TARGET"
            CHECKPOINT_DIR=""
            CHECKPOINT_STEP=""
        fi
    else
        echo "Warning: auto merge script not found at $AUTO_MERGE_SCRIPT; proceeding without auto-merge."
    fi
fi

# Evaluation dataset
# You can override this by setting EVAL_DATA environment variable
EVAL_DATA=${EVAL_DATA:-DFAR/data/slidevqa_train.parquet}
# Search engine URL
#SEARCH_URL=${SEARCH_URL:-"http://0.0.0.0:8001/search"}
SEARCH_URL=${SEARCH_URL:-"http://0.0.0.0:8001/search_limited"}
# Maximum tool calling turns
MAX_TURNS=${MAX_TURNS:-16}

# Reward Model Configuration
USE_LOCAL_RM=${USE_LOCAL_RM:-true}
LOCAL_RM_PATH=${LOCAL_RM_PATH:-"DFAR/models/Skywork-Reward-V2-Llama-3.2-3B"}
LOCAL_RM_DEVICE=${LOCAL_RM_DEVICE:-"cpu"}

# API Model Configuration (optional)
USE_API=${USE_API:-false}
API_BASE_URL=${API_BASE_URL:-""}
API_KEY=${API_KEY:-""}
API_MODEL=${API_MODEL:-""}
API_TIMEOUT=${API_TIMEOUT:-180}
API_MAX_RETRIES=${API_MAX_RETRIES:-3}

# Evaluation batch size (smaller than training for stability)
BATCH_SIZE=${BATCH_SIZE:-16}
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# Maximum samples to evaluate (set to empty for all samples)
MAX_SAMPLES=${MAX_SAMPLES:-""}

# GPU memory utilization (can be higher for inference-only)
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.5}

# Number of agent workers per GPU
N_AGENT=${N_AGENT:-1}

# Sampling parameters
TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.9}

# Maximum model context length
MAX_MODEL_LEN=${MAX_MODEL_LEN:-40448}

# Number of images to inject on first turn
FIRST_TURN_TOP_K=${FIRST_TURN_TOP_K:-5}


# Output directory for evaluation results
OUTPUT_DIR=${OUTPUT_DIR:-"${CODE_DIR}/outputs/eval_$(date +%Y%m%d_%H%M%S)"}
mkdir -p "$OUTPUT_DIR"

echo ""
echo "=========================================="
echo "Agent Evaluation Configuration"
echo "=========================================="
echo "Mode: $EVAL_MODE"
echo "Base Model: $MODEL_PATH"
if [ -n "$BASE_MODEL_PATH" ]; then
    echo "Base Model for Tokenizer: $BASE_MODEL_PATH"
fi
if [ -n "$CHECKPOINT_DIR" ]; then
    echo "Checkpoint Dir: $CHECKPOINT_DIR"
    if [ -n "$CHECKPOINT_STEP" ]; then
        echo "Checkpoint Step: $CHECKPOINT_STEP"
    else
        echo "Checkpoint Step: Latest"
    fi
else
    echo "Using base model (no checkpoint)"
fi
echo "Dataset: $EVAL_DATA"
echo "Output: $OUTPUT_DIR"
echo "Batch Size: $BATCH_SIZE"
echo "Max Turns: $MAX_TURNS"
echo "Max Samples: ${MAX_SAMPLES:-All}"
echo "GPUs: $n_gpus"
echo "Agent Workers per GPU: $N_AGENT"
echo "Reward Model: $LOCAL_RM_PATH"
echo "Reward Model Device: $LOCAL_RM_DEVICE"
echo "=========================================="
echo ""

# Build command based on evaluation mode
if [ "$EVAL_MODE" = "full" ]; then
    # Full evaluation with all parameters
    CMD="python3 \"$EVAL_SCRIPT\" \
        --model_path \"$MODEL_PATH\" \
        --eval_data \"$EVAL_DATA\" \
        --output_dir \"$OUTPUT_DIR\" \
        --batch_size $BATCH_SIZE \
        --max_turns $MAX_TURNS \
        --max_prompt_length 38400 \
        --max_response_length 2048 \
        --search_url \"$SEARCH_URL\" \
        --use_local_rm $USE_LOCAL_RM \
        --local_rm_path \"$LOCAL_RM_PATH\" \
        --local_rm_device \"$LOCAL_RM_DEVICE\" \
        --gpu_memory_utilization $GPU_MEMORY_UTILIZATION \
        --n_gpus $n_gpus \
        --n_agent $N_AGENT \
        --temperature $TEMPERATURE \
        --top_p $TOP_P \
        --max_model_len $MAX_MODEL_LEN \
        --first_turn_top_k $FIRST_TURN_TOP_K \
        --api_base_url "$API_BASE_URL" \
        --api_key "$API_KEY" \
        --api_model "$API_MODEL" \
        --api_timeout $API_TIMEOUT \
        --api_max_retries $API_MAX_RETRIES"

    if [ "$USE_API" = "true" ]; then
        CMD="$CMD --use_api"
    fi
    
    # Add base_model_path if specified
    if [ -n "$BASE_MODEL_PATH" ]; then
        CMD="$CMD --base_model_path \"$BASE_MODEL_PATH\""
    fi
    
    # Add checkpoint parameters if specified
    if [ -n "$CHECKPOINT_DIR" ]; then
        CMD="$CMD --checkpoint_dir \"$CHECKPOINT_DIR\""
        if [ -n "$CHECKPOINT_STEP" ]; then
            CMD="$CMD --checkpoint_step $CHECKPOINT_STEP"
        fi
    fi
else
    # Simple evaluation with basic parameters
    CMD="python3 \"$EVAL_SCRIPT\" \
        --model_path \"$MODEL_PATH\" \
        --eval_data \"$EVAL_DATA\" \
        --output_dir \"$OUTPUT_DIR\" \
        --batch_size $BATCH_SIZE \
        --local_rm_path \"$LOCAL_RM_PATH\" \
        --local_rm_device \"$LOCAL_RM_DEVICE\""
fi

# Add max_samples if specified
if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
fi

# Add any additional arguments passed to the script
CMD="$CMD $@"

echo "Running evaluation..."
echo "Command: $CMD"
echo ""

# Run evaluation script
eval $CMD

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Evaluation complete!"
    echo "Results saved to: $OUTPUT_DIR"
    echo "=========================================="
    echo ""
    echo "View results:"
    echo "  cat $OUTPUT_DIR/metrics.json"
    echo "  cat $OUTPUT_DIR/results.json"
else
    echo ""
    echo "=========================================="
    echo "Evaluation failed with exit code: $EXIT_CODE"
    echo "=========================================="
fi

exit $EXIT_CODE