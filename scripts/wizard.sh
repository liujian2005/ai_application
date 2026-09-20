#!/usr/bin/env bash
# 人机分工向导：只有人能做的事（注册账号、拿 API Key、填凭据）由本脚本引导。
# 机器不猜 Key，也不回显 Key。
set -u

cd "$(dirname "$0")/.." || exit 1
GREEN='\033[32m'; YELLOW='\033[33m'; RED='\033[31m'; NC='\033[0m'
ok()   { printf "${GREEN}[OK]${NC} %s\n" "$1"; }
warn() { printf "${YELLOW}[!]${NC}  %s\n" "$1"; }
fail() { printf "${RED}[FAIL]${NC} %s\n" "$1"; }

printf "==== 服装门店陈列检查助手 · 环境向导 ====\n\n"
printf "本脚本只做三件事：检查运行环境、准备 .env、告诉你去哪拿 Key。\n"
printf "它不会、也无法替你注册账号或申请 Key。\n\n"

# 1) 运行环境
printf -- "--- 1/3 运行环境 ---\n"
if command -v python >/dev/null 2>&1; then ok "python: $(python -V 2>&1)"; else fail "未找到 python"; exit 1; fi
python - <<'PY' || fail "依赖不完整，请先执行：python -m pip install -r requirements.txt"
import importlib, sys
missing = [m for m in ("cv2","numpy","fastapi","uvicorn","yaml","PIL","requests","pydantic")
           if not importlib.util.find_spec(m)]
print(("[OK] 依赖齐备" if not missing else f"[FAIL] 缺少依赖: {', '.join(missing)}"))
sys.exit(1 if missing else 0)
PY
python -m agent.rules --check || exit 1

# 2) .env
printf -- "\n--- 2/3 凭据文件 ---\n"
if [ ! -f .env ]; then
  cp .env.example .env
  ok "已从 .env.example 创建 .env"
else
  ok ".env 已存在，未覆盖"
fi

set -a; . ./.env 2>/dev/null; set +a
provider="${VLM_PROVIDER:-mock}"
if [ "$provider" = "mock" ]; then
  warn "当前 VLM_PROVIDER=mock（离线占位模式）：功能可全部跑通，但结论会标注“演示模式”，不代表真实识别能力。"
else
  missing=""
  [ -z "${VLM_BASE_URL:-}" ] && missing="$missing VLM_BASE_URL"
  [ -z "${VLM_API_KEY:-}" ] && missing="$missing VLM_API_KEY"
  [ -z "${VLM_MODEL:-}" ] && missing="$missing VLM_MODEL"
  if [ -n "$missing" ]; then
    fail ".env 里缺少：$missing"
  else
    ok "已配置 provider=$provider，base_url 已填，model 已填，key 长度 ${#VLM_API_KEY}（不回显内容）"
  fi
fi

# 3) 去哪拿 Key
cat <<'TXT'

--- 3/3 如何拿到视觉模型 Key（任选一家，填进 .env）---

  阿里云百炼（通义千问-VL，最便宜）
    base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
    model:    qwen3-vl-flash
    入口:     百炼控制台 → API-KEY 管理

  火山方舟（豆包视觉）
    base_url: https://ark.cn-beijing.volces.com/api/v3
    model:    推理接入点 ID（ep-xxxx）或模型名
    入口:     方舟控制台 → API Key 管理 / 在线推理接入点

  智谱 GLM
    base_url: https://open.bigmodel.cn/api/paas/v4
    model:    glm-4v-flash
    入口:     智谱开放平台 → API Keys

  Kimi（Moonshot）
    base_url: https://api.moonshot.cn/v1
    model:    moonshot-v1-8k-vision-preview
    入口:     platform.moonshot.cn → API Key 管理

填法（自己填，不要把 Key 发给别人、不要贴进聊天记录或工单）：
  编辑 .env，把这三行改成：
    VLM_PROVIDER=openai_compat
    VLM_BASE_URL=<上面选的 base_url>
    VLM_MODEL=<上面选的 model>
    VLM_API_KEY=<你申请到的 Key>

填完后自检（不会打印 Key）：
  python -m agent.cli --photos .research/store1.jpg --camera 挂装正面 --store-id SH-0123
  看到 provider=openai_compat 且没有“演示模式”字样，即为真实链路打通。

安全提醒：
  - .env 已在 .gitignore 中；仓库任何位置都不得出现 Key。
  - 若 Key 曾经泄露（贴进聊天/截图/工单），请立即在控制台吊销并重新生成。

TXT
