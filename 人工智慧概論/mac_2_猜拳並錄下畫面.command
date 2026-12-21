#!/bin/bash
cd "$(dirname "$0")"
source ./mac_setup.sh || exit 1
echo
echo "猜拳模式並把畫面存成 demo_record.mp4：按空白鍵出拳，按 q 或 ESC 結束。"
.venv/bin/python main.py --mode rps --source "${CAM:-0}" --save demo_record.mp4
echo "影片已存到：$(pwd)/demo_record.mp4"
read -r -p "按 Enter 關閉…" _
