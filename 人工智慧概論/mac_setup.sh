#!/bin/bash
# Mac 共用：找 Python、建立虛擬環境、安裝套件（只有第一次會裝）
cd "$(dirname "$0")"
PY=""
for p in /opt/homebrew/bin/python3 /usr/local/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/Current/bin/python3 /usr/bin/python3; do
  if [ -x "$p" ] && "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' 2>/dev/null; then
    PY="$p"; break
  fi
done
if [ -z "$PY" ]; then
  echo "找不到 Python 3。請到 https://www.python.org/downloads/ 下載安裝 macOS 版，裝好後再點一次這個檔案。"
  read -r -p "按 Enter 關閉…" _; exit 1
fi
echo "使用 Python：$PY ($("$PY" --version))"
if [ ! -x .venv/bin/python ]; then
  echo "第一次執行：建立虛擬環境並安裝套件，約需 1～3 分鐘…"
  "$PY" -m venv .venv || { read -r -p "建立虛擬環境失敗，按 Enter 關閉…" _; exit 1; }
  .venv/bin/python -m pip install --upgrade pip -q
  .venv/bin/python -m pip install -r requirements.txt || { read -r -p "安裝套件失敗，按 Enter 關閉…" _; exit 1; }
  echo "套件安裝完成，先用照片測試一次："
  .venv/bin/python test_images.py
fi
