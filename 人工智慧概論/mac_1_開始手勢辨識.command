#!/bin/bash
cd "$(dirname "$0")"
source ./mac_setup.sh || exit 1
echo
echo "開啟鏡頭：按 1 手勢、2 數手指、3 猜拳（空白鍵出拳），按 q 或 ESC 結束。"
echo "第一次會跳出「終端機想取用相機」，請按允許。"
.venv/bin/python main.py --source "${CAM:-0}"
read -r -p "程式已結束，按 Enter 關閉…" _
