#!/usr/bin/env bash
# 多机连通性测试脚本
# 用法: lizrun lpai start -j train -n 2 ... -c "test_multinode_connectivity.sh"
set -uo pipefail

echo "============================================"
echo "RANK       : ${RANK}"
echo "MASTER_ADDR: ${MASTER_ADDR}"
echo "Hostname   : $(hostname)"
echo "Local IP   : $(hostname -I | awk '{print $1}')"
echo "============================================"

# 防止单机误跑
LOCAL_IP=$(hostname -I | awk '{print $1}')
if [ "${RANK}" = "0" ] && [ "${MASTER_ADDR}" = "${LOCAL_IP}" ] && [ -z "${WORLD_SIZE:-}" ]; then
    echo "⚠️  检测到单机运行，请用 lizrun -n 2 提交，否则测试无意义。"
fi

TEST_PORT=12345

if [ "${RANK}" = "0" ]; then
    echo "[Node 0] 启动监听，等待 Node 1 连接 (port ${TEST_PORT})..."
    python3 - <<'EOF'
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(('0.0.0.0', 12345))
s.listen(1)
conn, addr = s.accept()
msg = conn.recv(1024).decode()
print(f"[Node 0] 收到来自 {addr} 的消息: {msg}")
conn.close()
s.close()
EOF
    echo "[Node 0] ✅ 连通性测试通过！"
else
    echo "[Node ${RANK}] 等待 Node 0 (${MASTER_ADDR}) 启动监听..."
    sleep 5s
    echo "[Node ${RANK}] 尝试连接 ${MASTER_ADDR}:${TEST_PORT}..."
    python3 - <<EOF
import socket, sys
s = socket.socket()
try:
    s.connect(('${MASTER_ADDR}', ${TEST_PORT}))
    s.sendall(b'Hello from Node ${RANK} ($(hostname))')
    s.close()
    print("[Node ${RANK}] ✅ 成功发送消息到 Node 0！")
except Exception as e:
    print(f"[Node ${RANK}] ❌ 连接失败: {e}")
    sys.exit(1)
EOF
fi

# 测试结束后占住机器，防止被释放
echo "[Node ${RANK}] 连通性测试完成，启动 ghost 保持机器存活..."
bash /lpai/volumes/base-4o-lx-my/zhenglihao/script/tmp/lizrun_leo.sh
