#!/usr/bin/env bash
# =============================================================================
# VD-RLSD paper-exact on MMFineReason-123K
# 2 nodes x 8 GPUs = 16 GPUs total, ALL for student actor+rollout.
# Teacher vLLM colocated (time-multiplexed with rollout), syncs every 10 steps.
#
# 与 local-forward 脚本的关键区别：
#   - distillation.enabled=True       — 独立 vLLM teacher 进程（colocated）
#   - enable_resource_pool=False      — teacher 进入 global_pool，与 rollout 时分复用（无需额外 GPU）
#   - teacher 权重每 10 步从 actor 同步一次（rlsd_teacher_sync_interval=10）
#   - teacher 自动走 VD-RLSD 模式：读取 vd_rlsd_degradation_mode 对图像退化
#   - distillation_loss_coef=0.0      — 不叠加额外蒸馏 loss，只用 VD-RLSD advantage 加权
#
# Teacher 输入：[degraded_prompt（noimg/black/white） | response]
# Student 输入：[prompt | response]
#
# Launch behavior:
#   - RANK=0: start Ray head -> wait cluster ready -> launch training
#   - RANK>0: connect to Ray head -> stay alive
# =============================================================================

set -xeuo pipefail

# =============================================================================
# 0. Env
# =============================================================================
source /lpai/volumes/base-4o-lx-my/zhenglihao/env/conda/bin/activate
conda activate verl071

test -e /lpai-running/env && source /lpai-running/env || true

export RANK=${RANK:-${LPAI_RANK:-0}}
export NODE_NUM=${NODE_NUM:-${WORLD_SIZE:-2}}
export MASTER_ADDR=${MASTER_ADDR:-${LPAI_MASTER_0_HOST:-"127.0.0.1"}}
export WORKER_ADDR=${WORKER_ADDR:-${LPAI_WORKER_0_HOST:-""}}

export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_ADDRESS="auto"

RAY_PORT=${RAY_PORT:-6379}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

if [ "${RANK}" = "0" ]; then
    NODE_IP="${MASTER_ADDR}"
else
    NODE_IP="${WORKER_ADDR}"
fi

if [ -z "${NODE_IP}" ]; then
    NODE_IP=$(hostname -I | awk '{print \$1}')
fi

export NODE_IP
export VLLM_HOST_IP="${NODE_IP}"

echo "[env] RANK=${RANK}"
echo "[env] NODE_NUM=${NODE_NUM}"
echo "[env] MASTER_ADDR=${MASTER_ADDR}"
echo "[env] WORKER_ADDR=${WORKER_ADDR}"
echo "[env] NODE_IP=${NODE_IP}"
echo "[env] VLLM_HOST_IP=${VLLM_HOST_IP}"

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

# 与 local-forward 主方案一致（lambda 不衰减，全程使用视觉退化信号）
RLSD_LAMBDA_INIT=0.5
RLSD_LAMBDA_DECAY_STEPS=50
RLSD_EPS_W=0.2
RLSD_TEACHER_SYNC_INTERVAL=10   # 每 10 步同步一次（类 DQN target network）

# VD-RLSD 退化模式：noimg / black / white
DEGRADATION_MODE=${DEGRADATION_MODE:-noimg}

# VD-RLSD delta / weight 模式
VD_RLSD_DELTA_MODE=${VD_RLSD_DELTA_MODE:-train}
VD_RLSD_WT_MODE=${VD_RLSD_WT_MODE:-rlsd_style}

# 2 nodes × 8 GPUs = 16 GPUs, all for student (teacher colocated/time-multiplexed)
STUDENT_GPUS_PER_NODE=8

# Teacher: colocated with rollout, TP=1
TEACHER_WORLD_SIZE=1

STUDENT_MICRO_BSZ_PER_GPU=8
STUDENT_MAX_TOKEN_LEN_PER_GPU=$(( STUDENT_MICRO_BSZ_PER_GPU * (MAX_PROMPT + MAX_RESPONSE_LENGTH) ))
USE_DYNAMIC_BSZ=True

USE_FUSED_KERNELS=True

SAVE_CHECKPOINT_DIR="/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints"
PROJECT_NAME="vd_rlsd_paper_exact_h200_ray_auto"
EXP_NAME="vd_rlsd_paper_exact/model-${MODEL_NAME}/mmfinereason_2node16gpu_mbsz4_${DEGRADATION_MODE}_${VD_RLSD_WT_MODE}_${VD_RLSD_DELTA_MODE}_lamda0_5_step50_$(date +%m%d)"

VERL_ROOT="/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1"
VERL_DATA_ROOT="/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format"
TRAIN_FILE="${VERL_DATA_ROOT}/train.parquet"
VAL_FILE="${VERL_DATA_ROOT}/val.parquet"

mkdir -p "${SAVE_CHECKPOINT_DIR}"

# =============================================================================
# 2. Cleanup
# =============================================================================
rm -rf /tmp/torchinductor_root || true
rm -rf ~/.triton/cache || true
rm -rf ~/.cache/torch/kernels || true

ray stop -f > /dev/null 2>&1 || true
sleep 2

# =============================================================================
# 3. Ray cluster
# =============================================================================
if [ "${RANK}" = "0" ]; then
    echo "========== [Master] Start Ray head at ${MASTER_ADDR}:${RAY_PORT} =========="
    ray start \
        --head \
        --node-ip-address="${NODE_IP}" \
        --port="${RAY_PORT}" \
        --num-gpus="${GPUS_PER_NODE}"

    echo "========== [Master] Wait a bit for workers =========="
    sleep 10

    echo "========== [Master] Ray status (pre-check) =========="
    ray status || true

    echo "========== [Master] Wait until all nodes are alive =========="
    python3 - <<'PY'
import os, time, ray

node_num = int(os.environ.get("NODE_NUM", "2"))
ray.init(address="auto")

for _ in range(60):
    nodes = [n for n in ray.nodes() if n.get("Alive", False)]
    addrs = [n.get("NodeManagerAddress", "unknown") for n in nodes]
    print(f"[wait-ray] alive_nodes={len(nodes)}/{node_num}, addrs={addrs}")
    if len(nodes) >= node_num:
        break
    time.sleep(2)
else:
    raise RuntimeError("Ray cluster not ready")
PY

    echo "========== [Master] Ray cluster ready, launch training =========="
    cd "${VERL_ROOT}"
    mkdir -p "$(dirname "${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXP_NAME}.log")"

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
        algorithm.adv_estimator=vd_rlsd \
        algorithm.use_kl_in_reward=False \
        algorithm.rlsd_lambda_init=${RLSD_LAMBDA_INIT} \
        algorithm.rlsd_lambda_decay_steps=${RLSD_LAMBDA_DECAY_STEPS} \
        algorithm.rlsd_eps_w=${RLSD_EPS_W} \
        algorithm.vd_rlsd_delta_mode=${VD_RLSD_DELTA_MODE} \
        algorithm.vd_rlsd_wt_mode=${VD_RLSD_WT_MODE} \
        algorithm.vd_rlsd_degradation_mode=${DEGRADATION_MODE} \
        actor_rollout_ref.model.path="${MODEL_PATH}" \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.use_fused_kernels=${USE_FUSED_KERNELS} \
        actor_rollout_ref.actor.use_torch_compile=True \
        actor_rollout_ref.rollout.enforce_eager=True \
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
        actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
        actor_rollout_ref.rollout.calculate_log_probs=False \
        actor_rollout_ref.rollout.max_model_len=${MAX_NUM_TOKENS} \
        actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_TOKENS} \
        actor_rollout_ref.rollout.max_num_seqs=128 \
        actor_rollout_ref.rollout.n=${N_ROLLOUTS} \
        +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
        distillation.enabled=True \
        distillation.teacher_model.enable_resource_pool=False \
        distillation.teacher_model.model_path="${MODEL_PATH}" \
        distillation.teacher_model.inference.name="${ROLLOUT_NAME}" \
        distillation.teacher_model.inference.tensor_model_parallel_size=4 \
        distillation.teacher_model.inference.enforce_eager=True \
        distillation.teacher_model.inference.gpu_memory_utilization=0.3 \
        distillation.teacher_model.inference.max_model_len=${MAX_NUM_TOKENS} \
        distillation.teacher_model.inference.max_num_batched_tokens=${MAX_NUM_TOKENS} \
        distillation.teacher_model.inference.max_num_seqs=128 \
        +distillation.teacher_model.inference.engine_kwargs.vllm.mm_processor_cache_gb=0 \
        distillation.distillation_loss.distillation_loss_coef=0.0 \
        distillation.distillation_loss.vd_rlsd_degradation_mode=${DEGRADATION_MODE} \
        distillation.distillation_loss.rlsd_teacher_sync_interval=${RLSD_TEACHER_SYNC_INTERVAL} \
        trainer.logger='["console","tensorboard"]' \
        trainer.project_name="${PROJECT_NAME}" \
        trainer.experiment_name="${EXP_NAME}" \
        trainer.n_gpus_per_node=${STUDENT_GPUS_PER_NODE} \
        trainer.nnodes=${NODE_NUM} \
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

    TB_SRC_DIR="/lpai/output/tensorboard_log/${PROJECT_NAME}/${EXP_NAME}"
    TB_DST_DIR="${SAVE_CHECKPOINT_DIR}/tensorboard_log/${PROJECT_NAME}/${EXP_NAME}"

    if [ -d "${TB_SRC_DIR}" ]; then
        mkdir -p "$(dirname "${TB_DST_DIR}")"
        cp -r "${TB_SRC_DIR}" "${TB_DST_DIR}" || true
        echo "[tensorboard] copied from ${TB_SRC_DIR} to ${TB_DST_DIR}"
    else
        echo "[tensorboard] source dir not found: ${TB_SRC_DIR}"
    fi
else
    echo "========== [Worker-${RANK}] Connect to Ray head ${MASTER_ADDR}:${RAY_PORT} from ${NODE_IP} =========="
    sleep 5

    until ray start \
        --address="${MASTER_ADDR}:${RAY_PORT}" \
        --node-ip-address="${NODE_IP}" \
        --num-gpus="${GPUS_PER_NODE}"; do
        echo "[Worker-${RANK}] failed to join ray cluster, retry in 3 sec..."
        sleep 3
    done

    echo "========== [Worker-${RANK}] Joined Ray cluster =========="
    ray status || true

    echo "========== [Worker-${RANK}] Stay alive =========="
    sleep infinity
fi
