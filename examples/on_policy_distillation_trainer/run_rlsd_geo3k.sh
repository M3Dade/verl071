#!/usr/bin/env bash
# =============================================================================
# RLSD (RLVR with Self-Distillation) on Geo3K
# Paper: "Self-Distilled RLVR" (arXiv:2604.03128)
#
# Core algorithm (Algorithm 1 in paper):
#   1. Student samples G rollouts from π_θ(·|x)  [no privileged info at rollout]
#   2. Sequence-level advantage from verifier:
#        A = (R - μ_G) / σ_G
#   3. Token-level credit assignment via self-distillation (single extra forward pass):
#        Δ_t  = sg( log π_θ(y_t | x, r, y_{<t})   -- teacher mode (with answer r)
#                 - log π_θ(y_t | x,    y_{<t}) )  -- student mode
#        w_t  = exp( sign(A) · Δ_t )               -- evidence ratio
#        Â_t  = A · ((1-λ) + λ · clip(w_t, 1-ε_w, 1+ε_w))
#   4. Update policy with GRPO using token-level advantages Â_t
#
# Key differences from run_qwen3_vl_geo3k.sh (PG-style OPD):
#   - OPD:  external teacher (larger model), reward = -KL_distillation, NO task reward
#   - RLSD: self-teacher (same model + answer r), GRPO reward drives direction,
#           distillation modulates advantage MAGNITUDE only (multiplicative, not additive)
#
# ⚠️  IMPLEMENTATION NOTE:
#   RLSD's multiplicative advantage modulation is NOT in verl 0.7.1.
#   This script is split into two sections:
#     [A] Pure GRPO baseline — runs as-is
#     [B] GRPO+OPSD approximation — runs as-is (closest to RLSD without code changes)
#   To implement full RLSD, add the advantage modulation described in §4 of the paper
#   to verl/trainer/ppo/core_algos.py (new AdvantageEstimator or post-processing hook).
#
# Privileged info r for geo3k = ground-truth final answer (not reasoning trace).
# The paper explicitly states: "RLSD requires only the final ground-truth answer
# without any reasoning trace, making it the least demanding in terms of privileged info."
# =============================================================================

set -xeuo pipefail

############################ Quick Config ############################

ROLLOUT_NAME="vllm"

FAMILY="Qwen"
MODEL=Qwen3-VL-2B-Instruct   # paper uses 8B; adapt to your GPU budget

# RLSD mode: teacher = same model (self-distillation)
# Set SELF_TEACHER=True to use the same model path for teacher.
# The data loader must provide ground-truth answers in a `reward_model.ground_truth`
# or similar field so the teacher can be conditioned on r.
SELF_TEACHER=True

# ---------- Paper hyperparameters (Table 1 / §5.1) ----------
# GRPO clipping: ε_low=0.2, ε_high=0.28
CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28

# RLSD-specific
RLSD_LAMBDA_INIT=0.5      # λ: initial mixing coefficient, linearly decayed to 0
RLSD_LAMBDA_DECAY_STEPS=50  # decay λ → 0 over first 50 steps
RLSD_EPS_W=0.2              # ε_w: clip bound for evidence weight w_t
TEACHER_SYNC_INTERVAL=10    # synchronize teacher params every 10 steps (paper §5.1)

# Training scale (paper §5.1: 256 batch, 8 rollouts, 4096+4096 ctx on 4×8×H200)
# Adapt to your GPU setup:
MAX_PROMPT=4096
MAX_RESPONSE_LENGTH=4096
MAX_NUM_TOKENS=$(( MAX_PROMPT + MAX_RESPONSE_LENGTH + 1 ))
TRAIN_PROMPT_BSZ=64          # paper: 256; scale down proportionally
N_ROLLOUTS=8                 # G in paper
STUDENT_MICRO_BSZ_PER_GPU=1
STUDENT_MAX_TOKEN_LEN_PER_GPU=$(( STUDENT_MICRO_BSZ_PER_GPU * (MAX_PROMPT + MAX_RESPONSE_LENGTH) ))

STUDENT_WORLD_SIZE=4
LR=1e-6

USE_FUSED_KERNELS=True
ENFORCE_EAGER=False

PROJECT_NAME='verl_rlsd_geo3k'
EXP_NAME="rlsd/model-${MODEL}/geo3k"

############################ Paths ############################

geo3k_train_path=$DATA_PATH/geo3k/train.parquet
geo3k_test_path=$DATA_PATH/geo3k/test.parquet

TRAIN_FILES="['$geo3k_train_path']"
TEST_FILES="['$geo3k_test_path']"

############################ Parameter Groups ############################

DATA=(
    data.train_files="$TRAIN_FILES"
    data.val_files="$TEST_FILES"
    data.max_prompt_length=$MAX_PROMPT
    data.max_response_length=$MAX_RESPONSE_LENGTH
    data.train_batch_size=$TRAIN_PROMPT_BSZ
    data.filter_overlong_prompts=True
    data.truncation='error'
    data.shuffle=False
    data.image_key=images
)

MODEL_CFG=(
    actor_rollout_ref.model.path="${FAMILY}/${MODEL}"
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.use_fused_kernels=$USE_FUSED_KERNELS
    actor_rollout_ref.actor.use_torch_compile=True
    actor_rollout_ref.rollout.enforce_eager=$ENFORCE_EAGER
)

# ---------- GRPO (provides update direction) ----------
# Paper: no KL penalty, no entropy regularization for RLSD/GRPO.
# use_kl_in_reward=False matches paper §5.1.
ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

STUDENT=(
    actor_rollout_ref.actor.optim.lr=$LR
    actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_PROMPT_BSZ
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$STUDENT_MICRO_BSZ_PER_GPU
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$STUDENT_MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.clip_ratio_low=$CLIP_RATIO_LOW
    actor_rollout_ref.actor.clip_ratio_high=$CLIP_RATIO_HIGH
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1
)

ROLLOUT=(
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$STUDENT_MICRO_BSZ_PER_GPU
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$STUDENT_MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.name=$ROLLOUT_NAME
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8
    actor_rollout_ref.rollout.calculate_log_probs=False
    actor_rollout_ref.rollout.max_model_len=$MAX_NUM_TOKENS
    actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_NUM_TOKENS
    actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_TOKENS
    actor_rollout_ref.rollout.n=$N_ROLLOUTS
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
)

TRAINER=(
    trainer.logger='["console","wandb"]'
    trainer.project_name=$PROJECT_NAME
    trainer.experiment_name=$EXP_NAME
    trainer.n_gpus_per_node=$STUDENT_WORLD_SIZE
    trainer.nnodes=1
    trainer.save_freq=100
    trainer.test_freq=5
    trainer.total_epochs=15
    trainer.val_before_train=True
    trainer.use_legacy_worker_impl=disable
    trainer.resume_mode=disable
    trainer.log_val_generations=5
)

# =============================================================================
# [A] Section A: Pure GRPO baseline (no self-distillation)
#     Runs as-is. Matches paper's GRPO baseline.
# =============================================================================

if [[ "${MODE:-grpo_baseline}" == "grpo_baseline" ]]; then
    echo ">>> Running pure GRPO baseline (paper's GRPO, no distillation) <<<"
    python3 -m verl.trainer.main_ppo \
        --config-path=config \
        --config-name='ppo_trainer.yaml' \
        "${DATA[@]}" \
        "${ALGORITHM[@]}" \
        "${MODEL_CFG[@]}" \
        "${ROLLOUT[@]}" \
        "${STUDENT[@]}" \
        "${TRAINER[@]}" \
        trainer.experiment_name="grpo_baseline/model-${MODEL}/geo3k" \
        "$@"

# =============================================================================
# [B] Section B: GRPO+OPSD approximation (closest to RLSD in current verl)
#     Runs as-is. Note: this is the paper's GRPO+OPSD baseline, not full RLSD.
#     Difference: additive KL loss combination vs multiplicative advantage modulation.
#
#     Teacher = same model path (self-distillation), conditioned on answer r.
#     Requires: data contains ground-truth answer accessible to teacher.
#
#     RLSD-specific params (λ, ε_w, teacher_sync_interval) are annotated but
#     require code implementation:
#       - λ mixing and ε_w clipping: verl/trainer/ppo/core_algos.py
#       - teacher_sync_interval: verl/trainer/ppo/ray_trainer.py
# =============================================================================

elif [[ "${MODE:-grpo_baseline}" == "grpo_opsd" ]]; then
    echo ">>> Running GRPO+OPSD (closest verl approximation to RLSD) <<<"

    # Self-distillation: teacher = same model as student
    SELF_TEACHER_WORLD_SIZE=$STUDENT_WORLD_SIZE

    DISTILLATION=(
        distillation.enabled=True
        distillation.num_workers=8
        # Self-teacher: same model, same size, no extra GPU budget
        distillation.teacher_model.enable_resource_pool=True
        distillation.teacher_model.n_gpus_per_node=$SELF_TEACHER_WORLD_SIZE
        distillation.teacher_model.nnodes=1
        distillation.teacher_model.model_path="${FAMILY}/${MODEL}"
        distillation.teacher_model.inference.tensor_model_parallel_size=1
        distillation.teacher_model.inference.name=$ROLLOUT_NAME
        distillation.teacher_model.inference.gpu_memory_utilization=0.8
        distillation.teacher_model.inference.enforce_eager=$ENFORCE_EAGER
        distillation.teacher_model.inference.max_model_len=$MAX_NUM_TOKENS
        distillation.teacher_model.inference.max_num_batched_tokens=$MAX_NUM_TOKENS
        distillation.teacher_model.inference.max_num_seqs=$MAX_NUM_TOKENS
        +distillation.teacher_model.inference.engine_kwargs.vllm.mm_processor_cache_gb=0

        # --- Distillation loss settings ---
        # K1: log π_student - log π_teacher (used with policy gradient)
        # For RLSD: this Δ_t is the basis of w_t = exp(sign(A)*Δ_t).
        # Here it enters additively (GRPO+OPSD); full RLSD needs multiplicative modulation.
        distillation.distillation_loss.loss_mode=k1
        distillation.distillation_loss.use_task_rewards=True      # GRPO direction enabled
        distillation.distillation_loss.use_policy_gradient=True   # distillation via PG
        distillation.distillation_loss.distillation_loss_coef=0.5 # λ_init; paper uses λ=0.5→0
        distillation.distillation_loss.loss_max_clamp=10.0        # ε_w analog
        distillation.distillation_loss.log_prob_min_clamp=-10.0
        distillation.distillation_loss.clip_ratio_low=$CLIP_RATIO_LOW
        distillation.distillation_loss.clip_ratio_high=$CLIP_RATIO_HIGH

        # RLSD paper params (below need code implementation for full effect):
        # distillation.rlsd.lambda_init=$RLSD_LAMBDA_INIT          # NOT YET IMPLEMENTED
        # distillation.rlsd.lambda_decay_steps=$RLSD_LAMBDA_DECAY_STEPS  # NOT YET IMPLEMENTED
        # distillation.rlsd.eps_w=$RLSD_EPS_W                      # NOT YET IMPLEMENTED
        # distillation.rlsd.teacher_sync_interval=$TEACHER_SYNC_INTERVAL  # NOT YET IMPLEMENTED
    )

    python3 -m verl.trainer.main_ppo \
        --config-path=config \
        --config-name='ppo_trainer.yaml' \
        "${DATA[@]}" \
        "${ALGORITHM[@]}" \
        "${MODEL_CFG[@]}" \
        "${DISTILLATION[@]}" \
        "${ROLLOUT[@]}" \
        "${STUDENT[@]}" \
        "${TRAINER[@]}" \
        trainer.experiment_name="grpo_opsd_approx/model-${MODEL}/geo3k" \
        "$@"

else
    echo "Usage: MODE=grpo_baseline|grpo_opsd bash $0"
    echo ""
    echo "  grpo_baseline : Pure GRPO (paper's GRPO baseline, runs as-is)"
    echo "  grpo_opsd     : GRPO+OPSD (closest to RLSD in verl 0.7.1, runs as-is)"
    echo ""
    echo "For full RLSD, implement multiplicative advantage modulation:"
    echo "  Â_t = A * ((1-λ) + λ * clip(exp(sign(A)*Δ_t), 1-ε_w, 1+ε_w))"
    echo "  in verl/trainer/ppo/core_algos.py, then add rlsd.* config fields."
    exit 1
fi

# =============================================================================
# Summary of what full RLSD implementation needs (beyond this script):
#
# 1. core_algos.py: New advantage estimator (e.g., AdvantageEstimator.RLSD) that:
#    - Takes GRPO advantages A as input
#    - Takes token-level Δ_t = log P_T - log P_S (from distillation worker)
#    - Returns Â_t = A * ((1-λ) + λ * clip(exp(sign(A)*Δ_t), 1-ε_w, 1+ε_w))
#    - Implements λ linear decay schedule over lambda_decay_steps
#
# 2. Distillation worker: Must pass Δ_t per-token to the policy updater
#    (not as a loss, but as per-token weights for advantage modulation).
#    Current framework uses distillation losses as rewards; RLSD uses them as
#    multiplicative advantage weights.
#
# 3. Teacher sync: Freeze teacher params, sync with student every 10 steps
#    (vs. current OPD which has a static external teacher).
#    Paper: "teacher model parameters are synchronized with the student every
#    10 training steps and kept frozen in between"
#
# 4. Data: Ground-truth answer r must be passed to the teacher's prompt context.
#    No reasoning trace needed — only the final answer.
# =============================================================================
