#!/usr/bin/env bash
# 多机版本：lizrun -n 2
# Node 0 (RANK=0): Ray head + student 训练 (8 GPUs)
# Node 1 (RANK=1): Ray worker + teacher 推理 (8 GPUs)
# 总计 16 GPUs = STUDENT(8) + TEACHER(8)
set -xeuo pipefail

############################ Quick Config ############################

ROLLOUT_NAME="vllm"

STUDENT_MODEL_PATH="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-2B-Instruct"
TEACHER_MODEL_PATH="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-4B-Instruct"

STUDENT_MODEL="Qwen3-VL-2B-Instruct"
TEACHER_MODEL="Qwen3-VL-4B-Instruct"

USE_POLICY_GRADIENT=True
DISTILLATION_LOSS_MODE="k1"
USE_FUSED_KERNELS=True

DISTILLATION_LOSS_MAX_CLAMP=10.0
DISTILLATION_LOG_PROB_MIN_CLAMP=-10.0

PROJECT_NAME='verl_on_policy_distillation_example_geo3k'

MAX_PROMPT=1024
MAX_RESPONSE_LENGTH=2048
MAX_NUM_TOKENS=$(( MAX_PROMPT + MAX_RESPONSE_LENGTH + 1 ))
TRAIN_PROMPT_BSZ=256
STUDENT_MICRO_BATCH_SIZE_PER_GPU=2
STUDENT_MAX_TOKEN_LEN_PER_GPU=$(( STUDENT_MICRO_BATCH_SIZE_PER_GPU * (MAX_PROMPT + MAX_RESPONSE_LENGTH) ))
USE_DYNAMIC_BSZ=True

# 2 节点：Node0 跑 student(8 GPUs)，Node1 跑 teacher(8 GPUs)
STUDENT_WORLD_SIZE=8
TEACHER_RESOURCE_POOL=True
TEACHER_WORLD_SIZE=8

ENFORCE_EAGER=False

EXP_NAME="fsdp/student-${STUDENT_MODEL}/teacher-${TEACHER_MODEL}/loss-${DISTILLATION_LOSS_MODE}/pg-${USE_POLICY_GRADIENT}/2nodes"

BASEDIR="/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1"

############################ Paths ############################

geo3k_train_path="/lpai/dataset/zhenglihao-data/0-1-1/geo3k/train.parquet"
geo3k_test_path="/lpai/dataset/zhenglihao-data/0-1-1/geo3k/test.parquet"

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

MODEL=(
    actor_rollout_ref.model.path="$STUDENT_MODEL_PATH"
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.use_fused_kernels=$USE_FUSED_KERNELS
    actor_rollout_ref.actor.use_torch_compile=True
    actor_rollout_ref.rollout.enforce_eager=$ENFORCE_EAGER
)

DISTILLATION=(
    distillation.enabled=True
    distillation.num_workers=8
    distillation.teacher_model.enable_resource_pool=$TEACHER_RESOURCE_POOL
    distillation.teacher_model.n_gpus_per_node=$TEACHER_WORLD_SIZE
    distillation.teacher_model.nnodes=1
    distillation.teacher_model.model_path="$TEACHER_MODEL_PATH"
    distillation.teacher_model.inference.tensor_model_parallel_size=1
    distillation.teacher_model.inference.name=$ROLLOUT_NAME
    distillation.teacher_model.inference.gpu_memory_utilization=0.8
    distillation.teacher_model.inference.enforce_eager=$ENFORCE_EAGER
    distillation.teacher_model.inference.max_model_len=$MAX_NUM_TOKENS
    distillation.teacher_model.inference.max_num_batched_tokens=$MAX_NUM_TOKENS
    distillation.teacher_model.inference.max_num_seqs=$MAX_NUM_TOKENS
    +distillation.teacher_model.inference.engine_kwargs.vllm.mm_processor_cache_gb=0
    distillation.distillation_loss.loss_mode=$DISTILLATION_LOSS_MODE
    distillation.distillation_loss.topk=64
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.use_policy_gradient=$USE_POLICY_GRADIENT
    distillation.distillation_loss.loss_max_clamp=$DISTILLATION_LOSS_MAX_CLAMP
    distillation.distillation_loss.log_prob_min_clamp=$DISTILLATION_LOG_PROB_MIN_CLAMP
)

STUDENT=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_PROMPT_BSZ
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$STUDENT_MICRO_BATCH_SIZE_PER_GPU
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$STUDENT_MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.actor.use_dynamic_bsz=$USE_DYNAMIC_BSZ
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1
)

ROLLOUT=(
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$STUDENT_MICRO_BATCH_SIZE_PER_GPU
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$STUDENT_MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$USE_DYNAMIC_BSZ
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.name=$ROLLOUT_NAME
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8
    actor_rollout_ref.rollout.calculate_log_probs=False
    actor_rollout_ref.rollout.max_model_len=$MAX_NUM_TOKENS
    actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_NUM_TOKENS
    actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_TOKENS
    actor_rollout_ref.rollout.n=1
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
)

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

TRAINER=(
    trainer.logger='["console","wandb","tensorboard"]'
    trainer.project_name=$PROJECT_NAME
    trainer.experiment_name=$EXP_NAME
    trainer.n_gpus_per_node=$STUDENT_WORLD_SIZE
    trainer.nnodes=1
    trainer.save_freq=200
    trainer.test_freq=5
    trainer.total_epochs=15
    trainer.val_before_train=True
    trainer.use_legacy_worker_impl=disable
    trainer.resume_mode=disable
    trainer.log_val_generations=5
)

############################ Ray 多机启动 ############################

echo "[train.sh] hostname=$(hostname)"
echo "[train.sh] RANK=${RANK:-}"
echo "[train.sh] MASTER_ADDR=${MASTER_ADDR:-}"
echo "[train.sh] which python3=$(which python3)"
python3 -V
python3 -c "import sys; print('[train.sh] python =', sys.executable)"
python3 -c "import tensordict; print('[train.sh] tensordict =', tensordict.__version__)"
python3 -c "import ray; print('[train.sh] ray =', ray.__version__)"

export REDIS_PORT=${REDIS_PORT:-6379}
export RAY_DEDUP_LOGS=0

if [ "${RANK}" = "0" ]; then
    export MASTER_ADDR=${MASTER_ADDR:-$(hostname -i | awk '{print \$1}')}
fi

# 清理残留 Ray，避免 session 冲突
ray stop --force || true
sleep 5

if [ "${RANK}" = "0" ]; then
    echo "[RANK=0] MASTER_ADDR=${MASTER_ADDR}"
    echo "[RANK=0] 启动 Ray head..."

    ray start --head \
        --node-ip-address="${MASTER_ADDR}" \
        --port="${REDIS_PORT}" \
        --include-dashboard=false \
        --disable-usage-stats \
        2>&1 | tee -a "ray_head_${RANK}.log"

    echo "[RANK=0] 等待 worker 节点加入 Ray 集群..."
    until python3 - <<'PY'
import sys
import ray

try:
    ray.init(address="auto", ignore_reinit_error=True)
    nodes = [n for n in ray.nodes() if n.get("Alive", False)]
    print(f"[ray-check] alive nodes = {len(nodes)}")
    for i, n in enumerate(nodes):
        print(f"[ray-check] node[{i}] ip={n.get('NodeManagerAddress')} alive={n.get('Alive')}")
    sys.exit(0 if len(nodes) >= 2 else 1)
except Exception as e:
    print(f"[ray-check] failed: {e}")
    sys.exit(1)
PY
    do
        echo "[RANK=0] 集群未就绪，10s 后重试..."
        sleep 10
    done

    echo "[RANK=0] Ray 集群已就绪，打印资源信息..."
    python3 - <<'PY'
import ray
ray.init(address="auto", ignore_reinit_error=True)
print("[ray] cluster_resources =", ray.cluster_resources())
print("[ray] available_resources =", ray.available_resources())
PY

else
    echo "[RANK=${RANK}] 启动 Ray worker，连接到 ${MASTER_ADDR}:${REDIS_PORT} ..."
    ray start --address="${MASTER_ADDR}:${REDIS_PORT}" --block \
        2>&1 | tee -a "ray_worker_${RANK}.log"
fi

############################ Launch ############################

if [ "${RANK}" = "0" ]; then
    echo "[RANK=0] 启动 verl 训练..."
    export RAY_ADDRESS="auto"

    python3 -m verl.trainer.main_ppo \
        --config-path="${BASEDIR}/verl/trainer/config" \
        --config-name='ppo_trainer.yaml' \
        "${DATA[@]}" \
        "${ALGORITHM[@]}" \
        "${MODEL[@]}" \
        "${DISTILLATION[@]}" \
        "${ROLLOUT[@]}" \
        "${STUDENT[@]}" \
        "${TRAINER[@]}" \
        "$@"
fi

# ############################ Ray 多机启动 ############################

# pip install -q "ray[default]"

# export REDIS_PORT=${REDIS_PORT:-6379}
# export RAY_DEDUP_LOGS=0

# # 清理残留的 Ray 进程，避免 session 冲突
# ray stop --force || true
# sleep 5

# if [ "${RANK}" = "0" ]; then
#     echo "[RANK=0] 启动 Ray head..."
#     ray start --head \
#         --node-ip-address="${MASTER_ADDR}" \
#         --port="${REDIS_PORT}" \
#         --include-dashboard=false \
#         --disable-usage-stats \
#         2>&1 | tee -a "ray_head_${RANK}.log"

#     echo "[RANK=0] 等待 worker 节点加入 Ray 集群..."

#     # 等待至少看到 2 个 alive node（head + 1 worker）
#     until python3 - <<'PY'
# import ray, time, sys
# try:
#     ray.init(address="auto", ignore_reinit_error=True)
#     nodes = [n for n in ray.nodes() if n.get("Alive", False)]
#     print(f"alive nodes = {len(nodes)}")
#     sys.exit(0 if len(nodes) >= 2 else 1)
# except Exception as e:
#     print(f"ray check failed: {e}")
#     sys.exit(1)
# PY
#     do
#         echo "[RANK=0] 当前 Ray 节点未就绪，10s 后重试..."
#         sleep 10
#     done

#     echo "[RANK=0] Ray 集群已就绪。"

# else
#     echo "[RANK=${RANK}] 启动 Ray worker，连接到 ${MASTER_ADDR}:${REDIS_PORT} ..."
#     ray start --address="${MASTER_ADDR}:${REDIS_PORT}" --block \
#         2>&1 | tee -a "ray_worker_${RANK}.log"
# fi

# ############################ Launch ############################

# if [ "${RANK}" = "0" ]; then
#     echo "[RANK=0] 提交训练任务..."
#     export RAY_ADDRESS="auto"

#     python3 -m verl.trainer.main_ppo \
#         --config-path="${BASEDIR}/verl/trainer/config" \
#         --config-name='ppo_trainer.yaml' \
#         "${DATA[@]}" \
#         "${ALGORITHM[@]}" \
#         "${MODEL[@]}" \
#         "${DISTILLATION[@]}" \
#         "${ROLLOUT[@]}" \
#         "${STUDENT[@]}" \
#         "${TRAINER[@]}" \
#         "$@"
# fi