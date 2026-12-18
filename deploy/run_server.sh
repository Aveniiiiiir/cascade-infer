#!/usr/bin/env bash
# 统一服务入口。systemd/supervisord 都通过 /bin/bash 调用，避免依赖执行位；
# 脚本自行读取 root-only env，旧 env 缺少新增键时按安全默认值升级。
set -euo pipefail
set -a
# shellcheck disable=SC1091
. /etc/cascade-infer/env
set +a
: "${CASCADE_MODEL:?请先在 /etc/cascade-infer/env 配置 CASCADE_MODEL（旧部署升级需迁移）}"
# 生产入口强制鉴权：空 key 会让 create_app 关闭鉴权，禁止通过本脚本部署。
# 本机无鉴权调试请直接运行 cascade.entrypoints.http.server，不要走此入口。
: "${CASCADE_API_KEY:?请先在 /etc/cascade-infer/env 配置 CASCADE_API_KEY}"
cd "${CASCADE_ROOT:-/root/cascade-release-327b3b4}"
# MAX_SEQS 默认 16 是 32GB 卡防 OOM 的安全值（24 实测触发 absorbed prefill
# 激活 OOM）；48GB+ 部署请在 env 显式设置 MAX_SEQS=24。
args=(
  --model "$CASCADE_MODEL"
  --host 127.0.0.1
  --port 8000
  --max-model-len "${MAX_LEN:-4096}"
  --max-num-seqs "${MAX_SEQS:-16}"
  --kv-cache-dtype "${CASCADE_KV_DTYPE:-bf16}"
  --api-key "$CASCADE_API_KEY"
)
if [ -n "${CASCADE_BACKEND:-}" ]; then args+=(--backend "$CASCADE_BACKEND"); fi
if [ -n "${CASCADE_DEVICE:-}" ]; then args+=(--device "$CASCADE_DEVICE"); fi
case "$(printf '%s' "${CASCADE_ALLOW_EXPERIMENTAL_NPU:-0}" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes|on) args+=(--allow-experimental-npu) ;;
esac
exec /root/miniconda3/bin/python -m cascade.entrypoints.http.server "${args[@]}"
