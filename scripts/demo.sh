#!/usr/bin/env bash
# 演示脚本：一条命令跑出完整检查报告（终端版）。用于汇报与验收。
set -u
cd "$(dirname "$0")/.." || exit 1

STORE_ID="${STORE_ID:-SH-0123}"
STORE_NAME="${STORE_NAME:-上海南京西路店}"
PHOTOS=(.research/store1.jpg .research/store2.jpg .research/store3.jpg .research/store4.jpg)
CAMERA="store1.jpg=挂装正面 store2.jpg=侧挂区 store3.jpg=叠装中岛 store4.jpg=挂装近景"

printf "================ 演示：门店陈列检查 ================\n"
printf "门店：%s %s\n" "$STORE_ID" "$STORE_NAME"
printf "照片：%s\n" "${PHOTOS[*]}"
printf "机位：%s\n\n" "$CAMERA"

python -m agent.cli --photos "${PHOTOS[@]}" \
  --store-id "$STORE_ID" --store-name "$STORE_NAME" --camera "$CAMERA"
status=$?

printf "\n小提示：\n"
printf "  - 未配置 Key 时 provider=mock，报告顶部会标注“演示模式”，结论不代表真实识别能力。\n"
printf "  - 报告 JSON / HTML 路径见上方输出，HTML 可用浏览器直接打开。\n"
printf "  - 想看页面版：python -m agent.cli --serve --port 8000，然后打开 http://127.0.0.1:8000\n"
exit $status
