#!/usr/bin/env bash
# =============================================================================
# RLSD (RL with Self-Distillation) on MMFineReason-123K
# Reproduces arXiv:2604.03128, §4, Table 2 "RLSD" entry
#
# Algorithm:
#   Â_t = A · ((1-λ) + λ · clip(exp(sign(A)·Δ_t), 1-ε_w, 1+ε_w))
#   where:
#     A   = GRPO-normalised outcome advantage
#     Δ_t = log P_T(y_t|x,r,y<t) − log P_S(y_t|x,y<t)
#           teacher sees ground-truth answer r; student does not
#     λ   = λ_init × max(0, 1 − step/λ_decay_steps)  (linear decay 0.5→0)
#
# Key differences from run_grpo_opd_self_mmfinereason.sh:
#   1. algorithm.adv_estimator=rlsd   (multiplicative modulation)
#   2. Teacher uses teacher_prompt column (question + answer r)
#   3. TOTAL_STEPS=200  (RLSD@200 > GRPO@400, paper's core claim)
#   4. distillation.enabled=False  (RLSD does NOT use additive K1 loss;
#      distillation signal enters only through the advantage modulation)
#
# NOTE – teacher weight sync (every 10 steps, paper §5.1):
#   Full paper reproduction requires periodically copying actor weights →
#   teacher vLLM engine. This is not yet implemented in verl 0.7.1.
#   Without sync, teacher stays frozen (= initial checkpoint). The λ decay
#   (0.5→0 over 50 steps) naturally reduces the stale-teacher impact over time.
#   Add sync support as a follow-up if results diverge from the paper.
#
# Prerequisites:
#   1. Re-run data preprocessing to generate teacher_prompt column:
#      python prepare_mmfinereason.py \
#          --input_dir /lpai/dataset/.../data \
#          --output_dir /lpai/volumes/.../MMFineReason-verl-format
#   2. Activate verl virtualenv
# =============================================================================

set -xeuo pipefail

# =============================================================================
# 🚀 自动化 Ray 集群组网模块 (基于 LPAI 环境变量)
# =============================================================================
echo "=========================================="
echo "🤖 开始自动组建 Ray 集群..."
echo "=========================================="

# 1. 强制清理历史残留 (防雷区)
echo "[1/3] 清理本地旧的 Ray 进程和缓存..."
ray stop --force || true
rm -rf /tmp/ray

# 检查平台是否提供了必须的 Master IP
if [ -z "$MASTER_ADDR" ]; then
    echo "❌ 错误: 找不到 MASTER_ADDR 环境变量，无法组建集群！"
    exit 1
fi

# 统一使用 6380 端口，避开系统默认的 6379 冲突
RAY_PORT=6380

# 2. 根据 RANK 环境变量，自动判断自己的身份
if [ "$RANK" == "0" ]; then
    echo "[2/3] 👑 识别为 Master 节点 (Rank 0)"
    echo "      本机将作为集群指挥中心: $MASTER_ADDR"
    
    # 启动 Master
    ray start --head --port=$RAY_PORT --node-ip-address=$MASTER_ADDR
    
    echo "[3/3] ✅ Master 节点启动完毕！等待 Worker 加入..."
    # 稍微等几秒钟，让状态刷新
    sleep 5
    ray status
    
else
    echo "[2/3] 👷 识别为 Worker 节点 (Rank $RANK)"
    echo "      等待 Master ($MASTER_ADDR:$RAY_PORT) 启动完成 (10秒)..."
    sleep 10
    
    # 用 Python 探针精准抓取本机用于连接 Master 的真实网卡 IP (最稳妥防冲突法)
    WORKER_IP=$(python3 -c "import socket; s=socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('$MASTER_ADDR', $RAY_PORT)); print(s.getsockname()[0]); s.close()")
    
    echo "      精准抓取到本机真实通信 IP: $WORKER_IP"
    echo "      正在连接到 Master..."
    
    # 启动 Worker 并加入 Master
    ray start --address="${MASTER_ADDR}:${RAY_PORT}" --node-ip-address=${WORKER_IP}
    
    echo "[3/3] ✅ Worker 节点已成功加入集群！"
fi

echo "=========================================="
echo "🌐 Ray 集群组网阶段结束！"
echo "=========================================="
# =============================================================================

rm -rf /tmp/torchinductor_root
rm -rf ~/.triton/cache
rm -rf ~/.cache/torch/kernels

############################ Quick Config ############################

ROLLOUT_NAME="vllm"

MODEL_PATH="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct"
MODEL_NAME="Qwen3-VL-8B-Instruct"

# Teacher = same model as student (self-distillation), frozen
# Teacher prompt includes ground-truth answer r (teacher_prompt column)
TEACHER_MODEL_PATH="$MODEL_PATH"

# Paper §5.1 hyperparameters
MAX_PROMPT=8192
MAX_RESPONSE_LENGTH=4096
MAX_NUM_TOKENS=$(( MAX_PROMPT + MAX_RESPONSE_LENGTH + 1 ))
# RLSD teacher needs extra headroom for the answer suffix ("\\n\\nThe answer is: <answer>").
# Empirical scan of MMFineReason train split: p99=110 tokens, max=828 tokens.
# Use 1024 tokens of headroom to cover all samples (828 + safety margin).
TEACHER_MAX_NUM_TOKENS=$(( MAX_NUM_TOKENS + 1024 ))

TRAIN_PROMPT_BSZ=256        # matches paper; gradient accumulation (32 steps, micro_bsz=1/GPU)
N_ROLLOUTS=8                # G=8 in paper
LR=1e-6

CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28        # asymmetric clipping (ε_low=0.2, ε_high=0.28)
TOTAL_STEPS=${TOTAL_STEPS:-200}   # RLSD@200 > GRPO@400 (paper's core claim); override: TOTAL_STEPS=400 bash ...

# RLSD-specific: λ decay and modulation clip
RLSD_LAMBDA_INIT=0.5        # λ_init in paper
RLSD_LAMBDA_DECAY_STEPS=50  # λ → 0 after 50 steps
RLSD_EPS_W=0.2              # ε_w clip range for exp(sign(A)·Δ_t)

# GPU layout: 8×H200 (140GB) single node
STUDENT_WORLD_SIZE=4
TEACHER_RESOURCE_POOL=True
TEACHER_WORLD_SIZE=4

STUDENT_MICRO_BSZ_PER_GPU=1
STUDENT_MAX_TOKEN_LEN_PER_GPU=$(( STUDENT_MICRO_BSZ_PER_GPU * (MAX_PROMPT + MAX_RESPONSE_LENGTH) ))
USE_DYNAMIC_BSZ=True

USE_FUSED_KERNELS=True
ENFORCE_EAGER=False
# Teacher uses enforce_eager=True to prevent H100 Hopper TMA descriptor failure (BUG-12):
# vllm-flash-attn Triton kernel crashes for specific effective sequence lengths.
# enforce_eager=True disables compiled Triton kernels entirely, avoiding TMA.
# Safe now that BUG-11 (dedup) is fixed: M=1 per image → masked_scatter never triggers.
# Performance cost is negligible: teacher is prefill-only, no decode loop.
TEACHER_ENFORCE_EAGER=True

SAVE_CHECKPOINT_DIR=/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints

PROJECT_NAME='rlsd_paper_reproduction_h100_node2'
EXP_NAME="rlsd/model-${MODEL_NAME}/mmfinereason"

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

# RLSD uses the teacher model to compute teacher_log_probs (delta_t source),
# but does NOT use additive K1 distillation loss.
# distillation.enabled=True so teacher inference runs and populates teacher_log_probs.
# distillation_loss fields are set to neutral values (use_task_rewards=True, coef=0).
DISTILLATION=(
    distillation.enabled=True
    distillation.num_workers=8

    distillation.teacher_model.enable_resource_pool=${TEACHER_RESOURCE_POOL}
    distillation.teacher_model.n_gpus_per_node=${TEACHER_WORLD_SIZE}
    distillation.teacher_model.nnodes=1
    distillation.teacher_model.model_path="${TEACHER_MODEL_PATH}"
    distillation.teacher_model.inference.tensor_model_parallel_size=1
    distillation.teacher_model.inference.name=${ROLLOUT_NAME}
    distillation.teacher_model.inference.gpu_memory_utilization=0.65
    distillation.teacher_model.inference.enforce_eager=${TEACHER_ENFORCE_EAGER}
    distillation.teacher_model.inference.max_model_len=${TEACHER_MAX_NUM_TOKENS}
    distillation.teacher_model.inference.max_num_batched_tokens=${TEACHER_MAX_NUM_TOKENS}
    distillation.teacher_model.inference.max_num_seqs=${TEACHER_MAX_NUM_TOKENS}
    +distillation.teacher_model.inference.engine_kwargs.vllm.mm_processor_cache_gb=0

    # No additive K1 loss — distillation enters only via RLSD advantage modulation
    distillation.distillation_loss.use_task_rewards=True
    distillation.distillation_loss.use_policy_gradient=True
    distillation.distillation_loss.loss_mode=k1
    distillation.distillation_loss.distillation_loss_coef=0.0   # disabled: coef=0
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
    algorithm.adv_estimator=rlsd
    algorithm.use_kl_in_reward=False
    algorithm.rlsd_lambda_init=${RLSD_LAMBDA_INIT}
    algorithm.rlsd_lambda_decay_steps=${RLSD_LAMBDA_DECAY_STEPS}
    algorithm.rlsd_eps_w=${RLSD_EPS_W}
)

TRAINER=(
    trainer.logger='["console","tensorboard"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXP_NAME}
    trainer.n_gpus_per_node=${STUDENT_WORLD_SIZE}
    trainer.nnodes=1
    trainer.save_freq=50
    trainer.test_freq=5
    trainer.total_training_steps=${TOTAL_STEPS}
    trainer.val_before_train=True
    trainer.use_legacy_worker_impl=disable
    trainer.resume_mode=disable
    trainer.log_val_generations=5
    trainer.default_local_dir="${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}"
)

############################ Launch ############################

# Clear stale torchinductor kernel cache to prevent BUG-06 (stale compiled kernels
# that were compiled for a different max_model_len causing device-side asserts).
rm -rf /tmp/torchinductor_root

############################ 启动训练 ############################
cd /lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1

# 🛑 核心拦截：只有 Master (Rank 0) 才有资格发布训练任务！
if [ "$RANK" == "0" ]; then
    echo "🚀 我是 Master，开始下发 PPO 训练任务！"
    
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
        "$@" 2>&1 | tee ${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}.log

else
    echo "💤 我是 Worker，我的 Ray 节点已加入集群，现在进入挂机待命状态..."
    # Worker 节点不能退出脚本，否则容器可能会被平台杀掉。让它无限休眠即可。
    tail -f /dev/null
fi