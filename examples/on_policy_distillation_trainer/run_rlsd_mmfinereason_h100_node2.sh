#!/usr/bin/env bash
# =============================================================================
# RLSD 多机极简版：Master 启动 Head，Worker 连接 Head
# =============================================================================

set -xeuo pipefail

# =============================================================================
# 0. 环境激活与平台变量加载
# =============================================================================
source /lpai/volumes/base-4o-lx-my/zhenglihao/env/conda/bin/activate
conda activate verl071

test -e /lpai-running/env && source /lpai-running/env
export RANK=${RANK:-0}
export NODE_NUM=${NODE_NUM:-2}
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

export NCCL_SOCKET_IFNAME=eth0  
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}') 

RAY_PORT=6379

# 杀掉可能残留的旧进程
ray stop -f > /dev/null 2>&1 || true
sleep 2

# =============================================================================
# 1. 核心组网逻辑：根据 RANK 分流
# =============================================================================
if [ "$RANK" == "0" ]; then
    # ---------------------------------------------------------
    # 【Master 节点逻辑】
    # ---------------------------------------------------------
    echo "========== [Master] 1. 启动 Ray Head =========="
    ray start --head --port=$RAY_PORT --num-gpus=8
    
    echo "========== [Master] 2. 强行等待 20 秒，让 Worker 连上来 =========="
    sleep 20
    
    echo "========== [Master] 3. 检查当前 Ray 集群资源 =========="
    ray status

    echo "========== [Master] 4. 开始执行 Python 训练任务 =========="
    rm -rf /tmp/torchinductor_root ~/.triton/cache ~/.cache/torch/kernels
    cd /lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1
    
    SAVE_CHECKPOINT_DIR="/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints"
    PROJECT_NAME='rlsd_paper_reproduction_h100_multinode'
    EXP_NAME="rlsd/model-Qwen3-VL-8B-Instruct/mmfinereason"
    mkdir -p $(dirname ${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}.log)

    python3 -m verl.trainer.main_ppo \
        --config-path=config \
        --config-name='ppo_trainer.yaml' \
        data.train_files="['/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/train.parquet']" \
        data.val_files="['/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/val.parquet']" \
        data.max_prompt_length=8192 \
        data.max_response_length=4096 \
        data.train_batch_size=256 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.shuffle=True \
        data.image_key=images \
        algorithm.adv_estimator=rlsd \
        algorithm.use_kl_in_reward=False \
        algorithm.rlsd_lambda_init=0.5 \
        algorithm.rlsd_lambda_decay_steps=50 \
        algorithm.rlsd_eps_w=0.2 \
        actor_rollout_ref.model.path="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct" \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.use_fused_kernels=True \
        actor_rollout_ref.actor.use_torch_compile=True \
        actor_rollout_ref.rollout.enforce_eager=True \
        distillation.enabled=True \
        distillation.num_workers=8 \
        distillation.teacher_model.enable_resource_pool=True \
        distillation.teacher_model.n_gpus_per_node=4 \
        distillation.teacher_model.nnodes=${NODE_NUM} \
        distillation.teacher_model.model_path="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct" \
        distillation.teacher_model.inference.tensor_model_parallel_size=1 \
        distillation.teacher_model.inference.name="vllm" \
        distillation.teacher_model.inference.gpu_memory_utilization=0.8 \
        distillation.teacher_model.inference.enforce_eager=True \
        distillation.teacher_model.inference.max_model_len=13313 \
        distillation.teacher_model.inference.max_num_batched_tokens=13313 \
        distillation.teacher_model.inference.max_num_seqs=64 \
        +distillation.teacher_model.inference.engine_kwargs.vllm.mm_processor_cache_gb=0 \
        distillation.distillation_loss.use_task_rewards=True \
        distillation.distillation_loss.use_policy_gradient=True \
        distillation.distillation_loss.loss_mode=k1 \
        distillation.distillation_loss.distillation_loss_coef=0.0 \
        distillation.distillation_loss.clip_ratio_low=0.2 \
        distillation.distillation_loss.clip_ratio_high=0.28 \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.ppo_mini_batch_size=256 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288 \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
        actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=12288 \
        actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.name="vllm" \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
        actor_rollout_ref.rollout.calculate_log_probs=False \
        actor_rollout_ref.rollout.max_model_len=12289 \
        actor_rollout_ref.rollout.max_num_batched_tokens=12289 \
        actor_rollout_ref.rollout.max_num_seqs=64 \
        actor_rollout_ref.rollout.n=8 \
        +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
        trainer.logger='["console","tensorboard"]' \
        trainer.project_name=${PROJECT_NAME} \
        trainer.experiment_name=${EXP_NAME} \
        trainer.n_gpus_per_node=4 \
        trainer.nnodes=${NODE_NUM} \
        trainer.save_freq=50 \
        trainer.test_freq=5 \
        trainer.total_training_steps=200 \
        trainer.val_before_train=True \
        trainer.use_legacy_worker_impl=disable \
        trainer.resume_mode=disable \
        trainer.log_val_generations=10 \
        trainer.default_local_dir="${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}" \
        +trainer.val_generations_to_log_to_file=True \
        +trainer.train_generations_to_log_to_file=True \
        trainer.save_train_rollouts=True \
        trainer.save_val_rollouts=True \
        "$@" 2>&1 | tee ${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}.log

else
    # ---------------------------------------------------------
    # 【Worker 节点逻辑】
    # ---------------------------------------------------------
    echo "========== [Worker] 1. 等待 5 秒，确保 Master 已经启动 Head =========="
    sleep 5
    
    echo "========== [Worker] 2. 开始连接 Master ($MASTER_ADDR) =========="
    # 使用 until 循环，万一连不上会一直重试，直到成功
    until ray start --address="${MASTER_ADDR}:${RAY_PORT}" --num-gpus=8; do
        echo "连接失败，3秒后重试..."
        sleep 3
    done
    
    echo "========== [Worker] 3. 成功加入 Ray 集群！挂机提供算力中... =========="
    sleep infinity
fi
# #!/usr/bin/env bash
# # =============================================================================
# # RLSD (RL with Self-Distillation) on MMFineReason-123K
# # Reproduces arXiv:2604.03128, §4, Table 2 "RLSD" entry
# #
# # Algorithm:
# #   Â_t = A · ((1-λ) + λ · clip(exp(sign(A)·Δ_t), 1-ε_w, 1+ε_w))
# #   where:
# #     A   = GRPO-normalised outcome advantage
# #     Δ_t = log P_T(y_t|x,r,y<t) − log P_S(y_t|x,y<t)
# #           teacher sees ground-truth answer r; student does not
# #     λ   = λ_init × max(0, 1 − step/λ_decay_steps)  (linear decay 0.5→0)
# #
# # Key differences from run_grpo_opd_self_mmfinereason.sh:
# #   1. algorithm.adv_estimator=rlsd   (multiplicative modulation)
# #   2. Teacher uses teacher_prompt column (question + answer r)
# #   3. TOTAL_STEPS=200  (RLSD@200 > GRPO@400, paper's core claim)
# #   4. distillation.enabled=False  (RLSD does NOT use additive K1 loss;
# #      distillation signal enters only through the advantage modulation)
# #
# # NOTE – teacher weight sync (every 10 steps, paper §5.1):
# #   Full paper reproduction requires periodically copying actor weights →
# #   teacher vLLM engine. This is not yet implemented in verl 0.7.1.
# #   Without sync, teacher stays frozen (= initial checkpoint). The λ decay
# #   (0.5→0 over 50 steps) naturally reduces the stale-teacher impact over time.
# #   Add sync support as a follow-up if results diverge from the paper.
# #
# # Prerequisites:
# #   1. Re-run data preprocessing to generate teacher_prompt column:
# #      python prepare_mmfinereason.py \
# #          --input_dir /lpai/dataset/.../data \
# #          --output_dir /lpai/volumes/.../MMFineReason-verl-format
# #   2. Activate verl virtualenv
# # =============================================================================

# set -xeuo pipefail

# rm -rf /tmp/torchinductor_root
# rm -rf ~/.triton/cache
# rm -rf ~/.cache/torch/kernels

# ############################ Quick Config ############################

# ROLLOUT_NAME="vllm"

# MODEL_PATH="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct"
# MODEL_NAME="Qwen3-VL-8B-Instruct"

# # Teacher = same model as student (self-distillation), frozen
# # Teacher prompt includes ground-truth answer r (teacher_prompt column)
# TEACHER_MODEL_PATH="$MODEL_PATH"

# # Paper §5.1 hyperparameters
# MAX_PROMPT=8192
# MAX_RESPONSE_LENGTH=4096
# MAX_NUM_TOKENS=$(( MAX_PROMPT + MAX_RESPONSE_LENGTH + 1 ))
# # RLSD teacher needs extra headroom for the answer suffix ("\\n\\nThe answer is: <answer>").
# # Empirical scan of MMFineReason train split: p99=110 tokens, max=828 tokens.
# # Use 1024 tokens of headroom to cover all samples (828 + safety margin).
# TEACHER_MAX_NUM_TOKENS=$(( MAX_NUM_TOKENS + 1024 ))

# TRAIN_PROMPT_BSZ=256        # matches paper; gradient accumulation (32 steps, micro_bsz=1/GPU)
# N_ROLLOUTS=8                # G=8 in paper
# LR=1e-6

# CLIP_RATIO_LOW=0.2
# CLIP_RATIO_HIGH=0.28        # asymmetric clipping (ε_low=0.2, ε_high=0.28)
# TOTAL_STEPS=${TOTAL_STEPS:-200}   # RLSD@200 > GRPO@400 (paper's core claim); override: TOTAL_STEPS=400 bash ...

# # RLSD-specific: λ decay and modulation clip
# RLSD_LAMBDA_INIT=0.5        # λ_init in paper
# RLSD_LAMBDA_DECAY_STEPS=50  # λ → 0 after 50 steps
# RLSD_EPS_W=0.2              # ε_w clip range for exp(sign(A)·Δ_t)

# # GPU layout: 8×H200 (140GB) single node
# STUDENT_WORLD_SIZE=8
# TEACHER_RESOURCE_POOL=True
# TEACHER_WORLD_SIZE=8

# STUDENT_MICRO_BSZ_PER_GPU=1
# STUDENT_MAX_TOKEN_LEN_PER_GPU=$(( STUDENT_MICRO_BSZ_PER_GPU * (MAX_PROMPT + MAX_RESPONSE_LENGTH) ))
# USE_DYNAMIC_BSZ=True

# USE_FUSED_KERNELS=True
# ENFORCE_EAGER=False
# # Teacher uses enforce_eager=True to prevent H100 Hopper TMA descriptor failure (BUG-12):
# # vllm-flash-attn Triton kernel crashes for specific effective sequence lengths.
# # enforce_eager=True disables compiled Triton kernels entirely, avoiding TMA.
# # Safe now that BUG-11 (dedup) is fixed: M=1 per image → masked_scatter never triggers.
# # Performance cost is negligible: teacher is prefill-only, no decode loop.
# TEACHER_ENFORCE_EAGER=True

# SAVE_CHECKPOINT_DIR=/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints

# PROJECT_NAME='rlsd_paper_reproduction_h100_node2'
# EXP_NAME="rlsd/model-${MODEL_NAME}/mmfinereason"

# mkdir -p "${SAVE_CHECKPOINT_DIR}"

# ############################ Paths ############################

# VERL_DATA_ROOT="/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format"
# TRAIN_FILE="${VERL_DATA_ROOT}/train.parquet"
# VAL_FILE="${VERL_DATA_ROOT}/val.parquet"

# TRAIN_FILES="['${TRAIN_FILE}']"
# VAL_FILES="['${VAL_FILE}']"

# ############################ Parameter Groups ############################

# DATA=(
#     data.train_files="${TRAIN_FILES}"
#     data.val_files="${VAL_FILES}"
#     data.max_prompt_length=${MAX_PROMPT}
#     data.max_response_length=${MAX_RESPONSE_LENGTH}
#     data.train_batch_size=${TRAIN_PROMPT_BSZ}
#     data.filter_overlong_prompts=True
#     data.truncation='error'
#     data.shuffle=True
#     data.image_key=images
# )

# MODEL=(
#     actor_rollout_ref.model.path="${MODEL_PATH}"
#     actor_rollout_ref.model.enable_gradient_checkpointing=True
#     actor_rollout_ref.model.use_remove_padding=True
#     actor_rollout_ref.model.use_fused_kernels=${USE_FUSED_KERNELS}
#     actor_rollout_ref.actor.use_torch_compile=True
#     # actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER}
#     actor_rollout_ref.rollout.enforce_eager=True
# )

# # RLSD uses the teacher model to compute teacher_log_probs (delta_t source),
# # but does NOT use additive K1 distillation loss.
# # distillation.enabled=True so teacher inference runs and populates teacher_log_probs.
# # distillation_loss fields are set to neutral values (use_task_rewards=True, coef=0).
# DISTILLATION=(
#     distillation.enabled=True
#     distillation.num_workers=8

#     distillation.teacher_model.enable_resource_pool=${TEACHER_RESOURCE_POOL}
#     distillation.teacher_model.n_gpus_per_node=${TEACHER_WORLD_SIZE}
#     distillation.teacher_model.nnodes=1
#     distillation.teacher_model.model_path="${TEACHER_MODEL_PATH}"
#     distillation.teacher_model.inference.tensor_model_parallel_size=1
#     distillation.teacher_model.inference.name=${ROLLOUT_NAME}
#     distillation.teacher_model.inference.gpu_memory_utilization=0.8
#     distillation.teacher_model.inference.enforce_eager=${TEACHER_ENFORCE_EAGER}
#     distillation.teacher_model.inference.max_model_len=${TEACHER_MAX_NUM_TOKENS}
#     distillation.teacher_model.inference.max_num_batched_tokens=${TEACHER_MAX_NUM_TOKENS}
#     distillation.teacher_model.inference.max_num_seqs=64
#     +distillation.teacher_model.inference.engine_kwargs.vllm.mm_processor_cache_gb=0

#     # No additive K1 loss — distillation enters only via RLSD advantage modulation
#     distillation.distillation_loss.use_task_rewards=True
#     distillation.distillation_loss.use_policy_gradient=True
#     distillation.distillation_loss.loss_mode=k1
#     distillation.distillation_loss.distillation_loss_coef=0.0   # disabled: coef=0
#     distillation.distillation_loss.clip_ratio_low=${CLIP_RATIO_LOW}
#     distillation.distillation_loss.clip_ratio_high=${CLIP_RATIO_HIGH}
# )

# STUDENT=(
#     actor_rollout_ref.actor.optim.lr=${LR}
#     actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_PROMPT_BSZ}
#     actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${STUDENT_MICRO_BSZ_PER_GPU}
#     actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${STUDENT_MAX_TOKEN_LEN_PER_GPU}
#     actor_rollout_ref.actor.use_dynamic_bsz=${USE_DYNAMIC_BSZ}
#     actor_rollout_ref.actor.fsdp_config.param_offload=False
#     actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
#     actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO_LOW}
#     actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH}
#     actor_rollout_ref.actor.ulysses_sequence_parallel_size=1
# )

# ROLLOUT=(
#     actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${STUDENT_MICRO_BSZ_PER_GPU}
#     actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${STUDENT_MAX_TOKEN_LEN_PER_GPU}
#     actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${USE_DYNAMIC_BSZ}
#     actor_rollout_ref.rollout.tensor_model_parallel_size=1
#     actor_rollout_ref.rollout.name=${ROLLOUT_NAME}
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.5
#     actor_rollout_ref.rollout.calculate_log_probs=False
#     actor_rollout_ref.rollout.max_model_len=${MAX_NUM_TOKENS}
#     actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_TOKENS}
#     actor_rollout_ref.rollout.max_num_seqs=64
#     actor_rollout_ref.rollout.n=${N_ROLLOUTS}
#     +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
# )

# ALGORITHM=(
#     algorithm.adv_estimator=rlsd
#     algorithm.use_kl_in_reward=False
#     algorithm.rlsd_lambda_init=${RLSD_LAMBDA_INIT}
#     algorithm.rlsd_lambda_decay_steps=${RLSD_LAMBDA_DECAY_STEPS}
#     algorithm.rlsd_eps_w=${RLSD_EPS_W}
# )

# TRAINER=(
#     trainer.logger='["console","tensorboard"]'
#     trainer.project_name=${PROJECT_NAME}
#     trainer.experiment_name=${EXP_NAME}
#     trainer.n_gpus_per_node=${STUDENT_WORLD_SIZE}
#     trainer.nnodes=1
#     trainer.save_freq=50
#     trainer.test_freq=5
#     trainer.total_training_steps=${TOTAL_STEPS}
#     trainer.val_before_train=True
#     trainer.use_legacy_worker_impl=disable
#     trainer.resume_mode=disable
#     trainer.log_val_generations=10
#     trainer.default_local_dir="${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}"
#         # 记录训练过程中的 samples
#     +trainer.val_generations_to_log_to_file=True 
#     +trainer.train_generations_to_log_to_file=True
#     trainer.save_train_rollouts=True
#     trainer.save_val_rollouts=True


# )

# ############################ Launch ############################

# # Clear stale torchinductor kernel cache to prevent BUG-06 (stale compiled kernels
# # that were compiled for a different max_model_len causing device-side asserts).
# rm -rf /tmp/torchinductor_root

# cd /lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1
# mkdir -p $(dirname ${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}.log)

# python3 -m verl.trainer.main_ppo \
#     --config-path=config \
#     --config-name='ppo_trainer.yaml' \
#     "${DATA[@]}" \
#     "${ALGORITHM[@]}" \
#     "${MODEL[@]}" \
#     "${DISTILLATION[@]}" \
#     "${ROLLOUT[@]}" \
#     "${STUDENT[@]}" \
#     "${TRAINER[@]}" \
#     "$@" 2>&1 | tee ${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}.log