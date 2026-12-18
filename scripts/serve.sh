#!/usr/bin/env bash
# Cascade HTTP 服务启动脚本（detached + pid 文件 + 日志）。
#
# 用法（集群）:
#   CASCADE_MODEL=/root/autodl-tmp/DeepSeek-V2-Lite API_KEY=sk-xxx \
#     bash scripts/serve.sh            # 默认端口 8000
#   CASCADE_MODEL=... PORT=8080 bash scripts/serve.sh
#
# 停止: kill "$(cat ${PIDFILE:-/root/cascade_server.pid})"
# 日志: tail -f ${LOG:-/root/cascade_server.log}
#
# 说明:
# - 模型加载需 7-10 分钟，就绪前 /v1/models 会连接被拒（正常）。
# - 32GB 卡建议 MAX_LEN=4096 MAX_SEQS=24；48GB+ 可放宽。
set -euo pipefail

: "${CASCADE_MODEL:?需要设置 CASCADE_MODEL 指向本地 HF 格式模型目录}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-4096}"
MAX_SEQS="${MAX_SEQS:-16}"
API_KEY="${API_KEY:-}"
LOG="${LOG:-/root/cascade_server.log}"
PIDFILE="${PIDFILE:-/root/cascade_server.pid}"
PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON=python
  elif [ -x /root/miniconda3/bin/python ]; then
    PYTHON=/root/miniconda3/bin/python
  else
    PYTHON=python3
  fi
fi

# 与 deploy/env.example / README 同名的 CASCADE_* 变量优先兼容；旧短变量仍可用。
KV_DTYPE="${KV_DTYPE:-${CASCADE_KV_DTYPE:-}}"
BACKEND="${BACKEND:-${CASCADE_BACKEND:-}}"
DEVICE="${DEVICE:-${CASCADE_DEVICE:-}}"
ALLOW_EXPERIMENTAL_NPU="${ALLOW_EXPERIMENTAL_NPU:-${CASCADE_ALLOW_EXPERIMENTAL_NPU:-0}}"

args=(--model "$CASCADE_MODEL" --port "$PORT" --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS")
[ -n "$API_KEY" ] && args+=(--api-key "$API_KEY")
[ -n "$KV_DTYPE" ] && args+=(--kv-cache-dtype "$KV_DTYPE")
[ -n "$BACKEND" ] && args+=(--backend "$BACKEND")
[ -n "$DEVICE" ] && args+=(--device "$DEVICE")
case "$(printf '%s' "${ALLOW_EXPERIMENTAL_NPU:-0}" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes|on) args+=(--allow-experimental-npu) ;;
esac

setsid nohup "$PYTHON" -m cascade.entrypoints.http.server "${args[@]}" \
  > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"

echo "started pid=$(cat "$PIDFILE") port=$PORT log=$LOG"
echo "等待就绪（模型加载 7-10 分钟）:"
echo "  until curl -sf http://localhost:$PORT/v1/models >/dev/null; do sleep 5; done"
