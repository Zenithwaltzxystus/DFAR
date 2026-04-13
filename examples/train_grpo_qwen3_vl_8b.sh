
#开启回显
set -x

export SWANLAB_MODE="local"  # cloud: 云端同步, local: 仅本地, disabled: 禁用
# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Get the code directory (parent of examples)
CODE_DIR="$(dirname "$SCRIPT_DIR")"

# Add verl to PYTHONPATH BEFORE changing directory
# This ensures Python can find the verl module
export PYTHONPATH="${CODE_DIR}/verl:${CODE_DIR}:${PYTHONPATH}"
echo "PYTHONPATH: $PYTHONPATH"

# Change to code directory so relative paths work correctly
cd "$CODE_DIR"
echo "Working directory: $(pwd)"

# Verify the module exists
if [ ! -f "${CODE_DIR}/verl/verl/trainer/main_ppo_dfar.py" ]; then
    echo "ERROR: main_ppo_dfar.py not found at ${CODE_DIR}/verl/verl/trainer/main_ppo_dfar.py"
    exit 1
fi
echo "Found main_ppo_dfar.py at ${CODE_DIR}/verl/verl/trainer/main_ppo_dfar.py"

#export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
export VLLM_USE_V1=1
export RAY_memory_usage_threshold=0.995
ENGINE=${1:-vllm}
# 设置可见GPU，默认使用所有GPU，可通过环境变量覆盖
# 用法: CUDA_VISIBLE_DEVICES=2,3,4,5 ./train_grpo_qwen3_vl_8b.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
# 根据CUDA_VISIBLE_DEVICES计算实际可用GPU数量
n_gpus=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

# Qwen3-VL-8B-Instruct 模型路径
model_path=DFAR/models/Qwen3-VL-8B-Thinking
#model_path=DFAR/models/Qwen3-VL-8B-Instruct
#model_path=DFAR/models/Qwen2.5-VL-7B-Instruct

train_batch_size=8
ppo_mini_batch_size=$((4 * n_gpus))
# 确保 train_batch_size >= ppo_mini_batch_size
if [ $ppo_mini_batch_size -gt $train_batch_size ]; then
    ppo_mini_batch_size=$train_batch_size
fi
ppo_micro_batch_size_per_gpu=1
log_prob_micro_batch_size_per_gpu=1
n_agent=5

# Memory optimization settings for 4x80GB GPUs
# Enable optimizer offload to reduce GPU memory usage during backward pass
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-True}
# Reduce vLLM GPU memory utilization to leave more room for training
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.45}

tensor_model_parallel_size=8
val_before_train=False
#search_url="http://0.0.0.0:8003/search_limited"
search_url="http://0.0.0.0:8005/search_limited"
#最大工具调用轮数
max_turns=12
# 第一轮注入图片数量
FIRST_TURN_TOP_K=${FIRST_TURN_TOP_K:-5}
project_name="dfar"
#experiment_name="grpo_w_crop_${n_gpus}_gpus_${max_turns}_maxturns_${n_agent}_ngroups_qwen3_vl_8b"
#export SWANLAB_LOG_DIR="DFAR/swanlab_${max_turns}_maxturns_${n_agent}_ngroups_qwen3_vl_8b" 
experiment_name="grpo_w3_new_${n_gpus}_gpus_${max_turns}_maxturns_${n_agent}_ngroups_qwen3_vl_8b"
export SWANLAB_LOG_DIR="DFAR/swanlab_w3_new_${max_turns}_maxturns_${n_agent}_ngroups_qwen3_vl_8b" 
# Reward Model Configuration
# Local Skywork-Reward model for reward computation
USE_LOCAL_RM=${USE_LOCAL_RM:-true}
LOCAL_RM_PATH=${LOCAL_RM_PATH:-"DFAR/models/Skywork-Reward-V2-Llama-3.2-3B"}
LOCAL_RM_DEVICE=${LOCAL_RM_DEVICE:-"cpu"}  # Use CPU to avoid GPU memory conflicts

# Curriculum reward scheduling (can be tuned for experiments)
CURRICULUM_ENABLED=${CURRICULUM_ENABLED:-true}
#w0 w_model,w_format,w_tools,w_ndcg
# W_0=${W_0:-"[0.50,0.20,0.10,0.20]"}
# W_1=${W_1:-"[0.70,0.10,0.10,0.10]"}
# W_2=${W_2:-"[0.70,0.10,0.15,0.05]"}


#w2
# W_0=${W_0:-"[0.40,0.20,0.30,0.10]"}
# W_1=${W_1:-"[0.50,0.10,0.20,0.10]"}
# W_2=${W_2:-"[0.70,0.10,0.15,0.05]"}

# TAU_1=${TAU_1:-0.25}
# TAU_2=${TAU_2:-0.80}
# CURRICULUM_K=${CURRICULUM_K:-12.0}
# TOOLS_W_S=${TOOLS_W_S:-3.0}
# TOOLS_W_C=${TOOLS_W_C:-1.0}
# TOOLS_W_O=${TOOLS_W_O:-2.0}
# TOOLS_BUDGET=${TOOLS_BUDGET:-$((max_turns - 1))}

#w1 w_model,w_format,w_tools,w_ndcg
W_0=${W_0:-"[0.50,0.20,0.20,0.10]"}
W_1=${W_1:-"[0.60,0.10,0.20,0.10]"}
W_2=${W_2:-"[0.70,0.10,0.15,0.05]"}
TAU_1=${TAU_1:-0.25}
TAU_2=${TAU_2:-0.70}
CURRICULUM_K=${CURRICULUM_K:-12.0}
TOOLS_W_S=${TOOLS_W_S:-3.0}
TOOLS_W_C=${TOOLS_W_C:-1.0}
TOOLS_W_O=${TOOLS_W_O:-2.0}
TOOLS_BUDGET=${TOOLS_BUDGET:-$((max_turns - 1))}

# Optional: use Jina embedding to compute Rel(y)=max_t cos(e_t,a)
TOOLS_EMBED_ENABLED=${TOOLS_EMBED_ENABLED:-true}
TOOLS_EMBED_MODEL_PATH=${TOOLS_EMBED_MODEL_PATH:-"DFAR/models/jina-embeddings-v4"}
TOOLS_EMBED_DEVICE=${TOOLS_EMBED_DEVICE:-"cpu"}


# Auto-resume from latest checkpoint unless disabled
RESUME_BASE_DIR="${CODE_DIR}/checkpoints/${project_name}/${experiment_name}"
RESUME_MODE="disable"
RESUME_FROM_PATH=""

if [ -d "$RESUME_BASE_DIR" ]; then
    if [ -n "$GLOBAL_STEP" ]; then
        CANDIDATE_PATH="${RESUME_BASE_DIR}/global_step_${GLOBAL_STEP}"
        if [ -d "$CANDIDATE_PATH" ]; then
            RESUME_MODE="resume_path"
            RESUME_FROM_PATH="$CANDIDATE_PATH"
        else
            echo "[WARN] GLOBAL_STEP=${GLOBAL_STEP} not found under ${RESUME_BASE_DIR}"
        fi
    else
        LATEST_STEP_DIR=$(ls -d "${RESUME_BASE_DIR}/global_step_"* 2>/dev/null | sort -t '_' -k3 -n | tail -n 1)
        if [ -n "$LATEST_STEP_DIR" ] && [ -d "$LATEST_STEP_DIR" ]; then
            RESUME_MODE="resume_path"
            RESUME_FROM_PATH="$LATEST_STEP_DIR"
        fi
    fi
fi

if [ "$RESUME_MODE" = "resume_path" ]; then
    echo "[INFO] Resuming from checkpoint: $RESUME_FROM_PATH"
else
    echo "[INFO] No checkpoint found, training from scratch"
fi

# Run the script directly to avoid conflicts with installed verl package
python3 "${CODE_DIR}/verl/verl/trainer/main_ppo_dfar.py" \
    algorithm.adv_estimator=grpo \
    data.train_files=DFAR/data/slidevqa.parquet \
    data.val_files=DFAR/data/slidevqa.parquet \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=40960 \
    data.max_response_length=28672 \
    data.image_key=images \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.actor.optim.lr=1e-7 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OPTIMIZER_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$tensor_model_parallel_size \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.top_p=0.9 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.max_model_len=65536 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.n=1 \
    ++actor_rollout_ref.rollout.n_agent=$n_agent \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    ++reward_model.reward_manager='rm' \
    ++reward_model.use_local_rm=$USE_LOCAL_RM \
    ++reward_model.local_rm_path=$LOCAL_RM_PATH \
    ++reward_model.local_rm_device=$LOCAL_RM_DEVICE \
    ++reward_model.curriculum_enabled=$CURRICULUM_ENABLED \
    ++reward_model.curriculum_w0=$W_0 \
    ++reward_model.curriculum_w1=$W_1 \
    ++reward_model.curriculum_w2=$W_2 \
    ++reward_model.curriculum_tau1=$TAU_1 \
    ++reward_model.curriculum_tau2=$TAU_2 \
    ++reward_model.curriculum_k=$CURRICULUM_K \
    ++reward_model.tools_ws=$TOOLS_W_S \
    ++reward_model.tools_wc=$TOOLS_W_C \
    ++reward_model.tools_wo=$TOOLS_W_O \
    ++reward_model.tools_budget=$TOOLS_BUDGET \
    ++reward_model.tools_embed_enabled=$TOOLS_EMBED_ENABLED \
    ++reward_model.tools_embed_model_path=$TOOLS_EMBED_MODEL_PATH \
    ++reward_model.tools_embed_device=$TOOLS_EMBED_DEVICE \
    ++retriever.first_turn_top_k=$FIRST_TURN_TOP_K \
    algorithm.kl_ctrl.kl_coef=0.0 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb','swanlab'] \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=$n_gpus \
    trainer.nnodes=1 \
    trainer.save_freq=21 \
    trainer.test_freq=252 \
    trainer.total_epochs=1 \
    trainer.resume_mode=$RESUME_MODE \
    trainer.resume_from_path=$RESUME_FROM_PATH \
    trainer.val_before_train=$val_before_train \
    actor_rollout_ref.actor.freeze_vision_tower=True \
    +retriever.url=$search_url \
    ++max_turns=$max_turns $@