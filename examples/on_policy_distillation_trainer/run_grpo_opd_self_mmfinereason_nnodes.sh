#!/usr/bin/env bash
# =============================================================================
# GRPO + OPD (self-teacher) on MMFineReason-123K — Multi-node
#
# Usage:
#   NNODES=4 bash run_grpo_opd_self_mmfinereason_nnodes.sh   # paper setting (4×8×H200)
#   NNODES=2 bash run_grpo_opd_self_mmfinereason_nnodes.sh   # 2-node variant
#
# Container environment variables (injected by platform):
#   RANK        - node rank; 0 = master, 1..N-1 = workers
#   MASTER_ADDR - IP / hostname of master node
#
# What this script does:
#   - GRPO: environment reward (answer correctness) drives update direction
#   - OPD:  same 8B model as frozen teacher provides K1 distillation signal
#           (additive combination with GRPO loss)
#
# Limitation vs. paper's GRPO+OPSD:
#   Teacher does NOT see the ground-truth answer r.
#   Acts as a KL penalty against initial weights as student trains.
# =============================================================================

export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_USE_V1=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0

set -xeuo pipefail

############################ Quick Config ############################

NNODES=${NNODES:-4}          # 4 = paper setting; override with: NNODES=2 bash ...
ROLLOUT_NAME="vllm"

MODEL_PATH="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct"
MODEL_NAME="Qwen3-VL-8B-Instruct"

# Teacher = same model as student (self-teacher, frozen)
TEACHER_MODEL_PATH="${MODEL_PATH}"

BASEDIR=/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1

# Distillation
DISTILLATION_LOSS_MODE="k1"
DISTILLATION_LOSS_COEF=0.5   # paper λ_init=0.5
DISTILLATION_LOSS_MAX_CLAMP=10.0
DISTILLATION_LOG_PROB_MIN_CLAMP=-10.0

# Paper §5.1 hyperparameters
MAX_PROMPT=4096
MAX_RESPONSE_LENGTH=4096
MAX_NUM_TOKENS=$(( MAX_PROMPT + MAX_RESPONSE_LENGTH + 1 ))

TRAIN_PROMPT_BSZ=256         # matches paper; gradient accumulation across GPUs
N_ROLLOUTS=8                 # G=8 in paper
LR=1e-6

CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28         # asymmetric clipping (ε_low=0.2, ε_high=0.28)
TOTAL_STEPS=${TOTAL_STEPS:-400}  # paper trains GRPO+OPSD for 400 steps; override: TOTAL_STEPS=200 bash ...

# GPU layout: 8×H200 per node
STUDENT_WORLD_SIZE=8
TEACHER_RESOURCE_POOL=True   # teacher shares GPU pool with student (time-multiplexed)
TEACHER_WORLD_SIZE=8         # teacher uses 1 full node (8 GPUs)

STUDENT_MICRO_BSZ_PER_GPU=1
STUDENT_MAX_TOKEN_LEN_PER_GPU=$(( STUDENT_MICRO_BSZ_PER_GPU * (MAX_PROMPT + MAX_RESPONSE_LENGTH) ))
USE_DYNAMIC_BSZ=True

USE_FUSED_KERNELS=True
ENFORCE_EAGER=False

SAVE_CHECKPOINT_DIR=/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints

PROJECT_NAME='rlsd_paper_reproduction'
EXP_NAME="grpo_opd_self/model-${MODEL_NAME}/mmfinereason"

############################ Paths ############################

VERL_DATA_ROOT="/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format"
TRAIN_FILE="${VERL_DATA_ROOT}/train.parquet"
VAL_FILE="${VERL_DATA_ROOT}/val.parquet"

TRAIN_FILES="['${TRAIN_FILE}']"
VAL_FILES="['${VAL_FILE}']"

############################ Parameter Groups ############################

DATA=(
    data.train_files="${TRAIN_FILES}"
    data.val_files="${VAL_FILES}"
    data.max_prompt_length=${MAX_PROMPT}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.train_batch_size=${TRAIN_PROMPT_BSZ}
    data.filter_overlong_prompts=True
    data.truncation='error'
    data.shuffle=True
    data.image_key=images
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.use_fused_kernels=${USE_FUSED_KERNELS}
    actor_rollout_ref.actor.use_torch_compile=True
    actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER}
)

DISTILLATION=(
    distillation.enabled=True
    distillation.num_workers=8

    # Self-teacher: same model as student (frozen during teacher inference)
    distillation.teacher_model.enable_resource_pool=${TEACHER_RESOURCE_POOL}
    distillation.teacher_model.n_gpus_per_node=${TEACHER_WORLD_SIZE}
    distillation.teacher_model.nnodes=1
    distillation.teacher_model.model_path="${TEACHER_MODEL_PATH}"
    distillation.teacher_model.inference.tensor_model_parallel_size=1
    distillation.teacher_model.inference.name=${ROLLOUT_NAME}
    distillation.teacher_model.inference.gpu_memory_utilization=0.8
    distillation.teacher_model.inference.enforce_eager=${ENFORCE_EAGER}
    distillation.teacher_model.inference.max_model_len=${MAX_NUM_TOKENS}
    distillation.teacher_model.inference.max_num_batched_tokens=${MAX_NUM_TOKENS}
    distillation.teacher_model.inference.max_num_seqs=${MAX_NUM_TOKENS}
    +distillation.teacher_model.inference.engine_kwargs.vllm.mm_processor_cache_gb=0

    # Loss config
    distillation.distillation_loss.loss_mode=${DISTILLATION_LOSS_MODE}
    distillation.distillation_loss.use_task_rewards=True
    distillation.distillation_loss.use_policy_gradient=True
    distillation.distillation_loss.distillation_loss_coef=${DISTILLATION_LOSS_COEF}
    distillation.distillation_loss.loss_max_clamp=${DISTILLATION_LOSS_MAX_CLAMP}
    distillation.distillation_loss.log_prob_min_clamp=${DISTILLATION_LOG_PROB_MIN_CLAMP}
    distillation.distillation_loss.clip_ratio_low=${CLIP_RATIO_LOW}
    distillation.distillation_loss.clip_ratio_high=${CLIP_RATIO_HIGH}
)

STUDENT=(
    actor_rollout_ref.actor.optim.lr=${LR}
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_PROMPT_BSZ}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${STUDENT_MICRO_BSZ_PER_GPU}
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${STUDENT_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.use_dynamic_bsz=${USE_DYNAMIC_BSZ}
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO_LOW}
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH}
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1
)

ROLLOUT=(
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${STUDENT_MICRO_BSZ_PER_GPU}
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${STUDENT_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${USE_DYNAMIC_BSZ}
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.name=${ROLLOUT_NAME}
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8
    actor_rollout_ref.rollout.calculate_log_probs=False
    actor_rollout_ref.rollout.max_model_len=${MAX_NUM_TOKENS}
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_TOKENS}
    actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_TOKENS}
    actor_rollout_ref.rollout.n=${N_ROLLOUTS}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
)

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

TRAINER=(
    trainer.logger='["console","tensorboard"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXP_NAME}
    trainer.n_gpus_per_node=${STUDENT_WORLD_SIZE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=50
    trainer.test_freq=5
    trainer.total_training_steps=${TOTAL_STEPS}   # 400 = paper GRPO+OPSD; 200 = enough for RLSD comparison
    trainer.val_before_train=True
    trainer.use_legacy_worker_impl=disable
    trainer.resume_mode=disable
    trainer.log_val_generations=5
    trainer.default_local_dir="${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}"
)

############################ Launch ############################

mkdir -p "${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}"

export REDIS_PORT=6379
export RAY_DEDUP_LOGS=0

if [ "${RANK}" = "0" ]; then
    ray start --head --port=${REDIS_PORT} --include-dashboard=true --disable-usage-stats \
        2>&1 | tee -a ray_master_${RANK}.log
    sleep 30s
else
    ray start --address="${MASTER_ADDR}:${REDIS_PORT}" --block \
        2>&1 | tee -a ray_worker_${RANK}.log
fi

if [ "${RANK}" = "0" ]; then
    export RAY_ADDRESS='http://127.0.0.1:8265'
    ray job submit --address ${RAY_ADDRESS} -- python3 -m verl.trainer.main_ppo \
        --config-path="${BASEDIR}/verl/trainer/config" \
        --config-name='ppo_trainer.yaml' \
        "${DATA[@]}" \
        "${ALGORITHM[@]}" \
        "${MODEL[@]}" \
        "${DISTILLATION[@]}" \
        "${ROLLOUT[@]}" \
        "${STUDENT[@]}" \
        "${TRAINER[@]}" \
        "$@" \
        2>&1 | sed 's/\x1B\[[0-9;]*[JKmsu]//g' \
        | tee "${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}.log"
fi
