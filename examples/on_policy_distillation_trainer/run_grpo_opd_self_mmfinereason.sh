#!/usr/bin/env bash
# =============================================================================
# GRPO + OPD (self-teacher) on MMFineReason-123K
# Approximation of paper's GRPO+OPSD baseline (arXiv:2604.03128)
#
# What this script does:
#   - GRPO: environment reward (answer correctness) drives update direction
#   - OPD:  same 8B model as frozen teacher provides K1 distillation signal
#           (additive combination with GRPO loss)
#
# Limitation vs. paper's GRPO+OPSD:
#   Teacher here does NOT see the ground-truth answer r.
#   True OPSD requires teacher to be conditioned on r; that needs code changes
#   to verl's teacher inference pipeline (pass answer r in teacher prompt).
#   Without r, teacher ≈ frozen checkpoint, so K1 = log π_student - log π_teacher
#   gradually grows as student trains → acts as a KL penalty against initial weights.
#
# Prerequisites:
#   1. Run data preprocessing first:
#      python prepare_mmfinereason.py \
#          --input_dir /lpai/dataset/.../data \
#          --output_dir /lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format
#   2. Activate verl virtualenv
# =============================================================================

set -xeuo pipefail

############################ Quick Config ############################

ROLLOUT_NAME="vllm"

MODEL_PATH="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct"
MODEL_NAME="Qwen3-VL-8B-Instruct"

# Teacher = same model as student (self-teacher, frozen)
# This is GRPO+OPD(self), closest to GRPO+OPSD runnable in current verl
TEACHER_MODEL_PATH="$MODEL_PATH"

# Distillation loss: K1 with policy gradient (same as run_qwen3_vl_geo3k.sh)
DISTILLATION_LOSS_MODE="k1"

# Paper §5.1 hyperparameters
MAX_PROMPT=8192
MAX_RESPONSE_LENGTH=4096
MAX_NUM_TOKENS=$(( MAX_PROMPT + MAX_RESPONSE_LENGTH + 1 ))

TRAIN_PROMPT_BSZ=256        # matches paper; single node uses gradient accumulation (32 steps, micro_bsz=1/GPU)
N_ROLLOUTS=8                # G=8 in paper
LR=1e-6

CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28        # paper uses asymmetric clipping (ε_low=0.2, ε_high=0.28)
TOTAL_STEPS=${TOTAL_STEPS:-400}  # paper trains GRPO+OPSD for 400 steps; override: TOTAL_STEPS=200 bash ...

DISTILLATION_LOSS_COEF=0.5  # weight of distillation loss; paper's λ_init=0.5
DISTILLATION_LOSS_MAX_CLAMP=10.0
DISTILLATION_LOG_PROB_MIN_CLAMP=-10.0

# GPU layout: 8×H200 (140GB) single node
# 8B model fits on 8 GPUs with FSDP without offloading
STUDENT_WORLD_SIZE=4
TEACHER_RESOURCE_POOL=True   # teacher shares GPU pool with student (time-multiplexed)
TEACHER_WORLD_SIZE=4

STUDENT_MICRO_BSZ_PER_GPU=1
STUDENT_MAX_TOKEN_LEN_PER_GPU=$(( STUDENT_MICRO_BSZ_PER_GPU * (MAX_PROMPT + MAX_RESPONSE_LENGTH) ))
USE_DYNAMIC_BSZ=True

USE_FUSED_KERNELS=True
ENFORCE_EAGER=False

SAVE_CHECKPOINT_DIR=/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints

PROJECT_NAME='rlsd_paper_reproduction'
EXP_NAME="grpo_opd_self/model-${MODEL_NAME}/mmfinereason"

mkdir -p "${SAVE_CHECKPOINT_DIR}"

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
    data.image_key=images   # matches 'images' column in preprocessed parquet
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
    distillation.distillation_loss.use_task_rewards=True          # KEY: GRPO + distillation
    distillation.distillation_loss.use_policy_gradient=True       # K1 via policy gradient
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
    algorithm.use_kl_in_reward=False   # paper: no KL penalty in reward
)

TRAINER=(
    trainer.logger='["console","tensorboard"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXP_NAME}
    trainer.n_gpus_per_node=${STUDENT_WORLD_SIZE}
    trainer.nnodes=1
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

cd /lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1

python3 -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name='ppo_trainer.yaml' \
    "${DATA[@]}" \
    "${ALGORITHM[@]}" \
    "${MODEL[@]}" \
    "${DISTILLATION[@]}" \
    "${ROLLOUT[@]}" \
    "${STUDENT[@]}" \
    "${TRAINER[@]}" \
    "$@"
