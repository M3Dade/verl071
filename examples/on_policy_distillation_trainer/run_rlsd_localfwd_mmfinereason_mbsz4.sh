#!/usr/bin/env bash
# =============================================================================
# RLSD (Local-Forward) on MMFineReason-123K — Single Node
# 1 node x 8 GPUs = 8 GPUs total
#
# Notes:
#   - Single-node version of the original multi-node script
#   - No Ray cluster head/worker branching
#   - Keep a local Ray runtime because VERL PPO commonly still depends on Ray
#   - distillation.enabled=False
#   - Actor does local-forward RLSD teacher behavior with its own current weights
# =============================================================================

set -xeuo pipefail

# =============================================================================
# 0. Env
# =============================================================================
source /lpai/volumes/base-4o-lx-my/zhenglihao/env/conda/bin/activate
conda activate verl071

test -e /lpai-running/env && source /lpai-running/env || true

export MASTER_ADDR=${MASTER_ADDR:-${LPAI_MASTER_0_HOST:-"127.0.0.1"}}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_ADDRESS="auto"

RAY_PORT=${RAY_PORT:-6379}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

NODE_IP="${MASTER_ADDR}"
export NODE_IP
export VLLM_HOST_IP="${NODE_IP}"

echo "[env] MASTER_ADDR=${MASTER_ADDR}"
echo "[env] NODE_IP=${NODE_IP}"
echo "[env] VLLM_HOST_IP=${VLLM_HOST_IP}"
echo "[env] GPUS_PER_NODE=${GPUS_PER_NODE}"

# =============================================================================
# 1. Common config
# =============================================================================
ROLLOUT_NAME="vllm"

MODEL_PATH="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct"
MODEL_NAME="Qwen3-VL-8B-Instruct"

MAX_PROMPT=8192
MAX_RESPONSE_LENGTH=4096
MAX_NUM_TOKENS=$(( MAX_PROMPT + MAX_RESPONSE_LENGTH + 1 ))

TRAIN_PROMPT_BSZ=256
N_ROLLOUTS=8
LR=1e-6

CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28
TOTAL_STEPS=${TOTAL_STEPS:-200}

RLSD_LAMBDA_INIT=0.5
RLSD_LAMBDA_DECAY_STEPS=50
RLSD_EPS_W=0.2

STUDENT_GPUS_PER_NODE=${STUDENT_GPUS_PER_NODE:-8}

STUDENT_MICRO_BSZ_PER_GPU=4
STUDENT_MAX_TOKEN_LEN_PER_GPU=$(( STUDENT_MICRO_BSZ_PER_GPU * (MAX_PROMPT + MAX_RESPONSE_LENGTH) ))
USE_DYNAMIC_BSZ=True

USE_FUSED_KERNELS=True

SAVE_CHECKPOINT_DIR="/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints"
PROJECT_NAME="rlsd_localfwd_h200_single"
EXP_NAME="rlsd_localfwd/model-${MODEL_NAME}/mmfinereason_1node8gpu_mbsz4_$(date +%m%d)"

VERL_ROOT="/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1"
VERL_DATA_ROOT="/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format"
TRAIN_FILE="${VERL_DATA_ROOT}/train.parquet"
VAL_FILE="${VERL_DATA_ROOT}/val.parquet"

mkdir -p "${SAVE_CHECKPOINT_DIR}"
mkdir -p "$(dirname "${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}.log")"

# =============================================================================
# 2. Cleanup
# =============================================================================
rm -rf /tmp/torchinductor_root || true
rm -rf ~/.triton/cache || true
rm -rf ~/.cache/torch/kernels || true

ray stop -f > /dev/null 2>&1 || true
sleep 2

# =============================================================================
# 3. Start local Ray
# =============================================================================
echo "========== Start local Ray head at ${NODE_IP}:${RAY_PORT} =========="
ray start \
    --head \
    --node-ip-address="${NODE_IP}" \
    --port="${RAY_PORT}" \
    --num-gpus="${GPUS_PER_NODE}"

echo "========== Ray status =========="
ray status || true

# =============================================================================
# 4. Launch training
# =============================================================================
cd "${VERL_ROOT}"

python3 -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name='ppo_trainer.yaml' \
    data.train_files="['${TRAIN_FILE}']" \
    data.val_files="['${VAL_FILE}']" \
    data.max_prompt_length=${MAX_PROMPT} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.train_batch_size=${TRAIN_PROMPT_BSZ} \
    data.filter_overlong_prompts=False \
    data.truncation='error' \
    data.shuffle=True \
    data.image_key=images \
    algorithm.adv_estimator=rlsd \
    algorithm.use_kl_in_reward=False \
    algorithm.rlsd_lambda_init=${RLSD_LAMBDA_INIT} \
    algorithm.rlsd_lambda_decay_steps=${RLSD_LAMBDA_DECAY_STEPS} \
    algorithm.rlsd_eps_w=${RLSD_EPS_W} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=${USE_FUSED_KERNELS} \
    actor_rollout_ref.actor.use_torch_compile=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    distillation.enabled=False \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_PROMPT_BSZ} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${STUDENT_MICRO_BSZ_PER_GPU} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${STUDENT_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.actor.use_dynamic_bsz=${USE_DYNAMIC_BSZ} \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO_LOW} \
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${STUDENT_MICRO_BSZ_PER_GPU} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${STUDENT_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${USE_DYNAMIC_BSZ} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name="${ROLLOUT_NAME}" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.rollout.max_model_len=${MAX_NUM_TOKENS} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_TOKENS} \
    actor_rollout_ref.rollout.max_num_seqs=64 \
    actor_rollout_ref.rollout.n=${N_ROLLOUTS} \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.n_gpus_per_node=${STUDENT_GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=5 \
    trainer.total_training_steps=${TOTAL_STEPS} \
    trainer.val_before_train=True \
    trainer.use_legacy_worker_impl=disable \
    trainer.resume_mode=disable \
    trainer.log_val_generations=10 \
    trainer.default_local_dir="${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}" \
    +trainer.val_generations_to_log_to_file=True \
    +trainer.train_generations_to_log_to_file=True \
    trainer.save_train_rollouts=True \
    trainer.save_val_rollouts=True \
    trainer.rollout_save_dir="${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}" \
    trainer.rollout_data_dir="${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}/train_rollouts" \
    trainer.validation_data_dir="${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}/val_rollouts" \
    "$@" 2>&1 | tee "${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}.log"

# =============================================================================
# 5. Copy tensorboard logs if present
# =============================================================================
TB_SRC_DIR="/lpai/output/tensorboard_log/${PROJECT_NAME}/${EXP_NAME}/${MODEL_NAME}"
TB_DST_DIR="${SAVE_CHECKPOINT_DIR}/tensorboard_log/${PROJECT_NAME}/${EXP_NAME}/${MODEL_NAME}"

if [ -d "${TB_SRC_DIR}" ]; then
    mkdir -p "$(dirname "${TB_DST_DIR}")"
    cp -r "${TB_SRC_DIR}" "${TB_DST_DIR}" || true
    echo "[tensorboard] copied from ${TB_SRC_DIR} to ${TB_DST_DIR}"
else
    echo "[tensorboard] source dir not found: ${TB_SRC_DIR}"
fi