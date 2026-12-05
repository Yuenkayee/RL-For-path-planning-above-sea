#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON_BIN:-python3}"
case "${1:-}" in
    ""|--install) ;;
    *) echo "用法：PYTHON_BIN=解释器 bash shell/check_planning_batch.sh [--install]" >&2; exit 2 ;;
esac
"$PY" -c 'import sys; sys.exit(0 if (3,11)<=sys.version_info[:2]<(3,14) else "请先指定已安装的 Python 3.11 至 3.13 解释器")'
if [[ -r /etc/os-release ]]; then
    . /etc/os-release
    printf '操作系统：%s\n' "$PRETTY_NAME"
fi
if [[ "${1:-}" == --install ]]; then
    mapfile -t deps < <("$PY" -c 'import tomllib; print(*tomllib.load(open("pyproject.toml","rb"))["project"]["dependencies"],sep="\n")')
    "$PY" -m pip install "${deps[@]}"
    if ! command -v fc-list >/dev/null || ! fc-list -f '%{family}\n' :lang=zh | grep -E 'Noto Sans CJK|Source Han Sans|WenQuanYi|SimHei' >/dev/null; then
        admin=()
        if (( EUID != 0 )); then admin=(sudo); fi
        "${admin[@]}" apt-get update
        "${admin[@]}" apt-get install -y fontconfig fonts-noto-cjk
        fc-cache -f
    fi
fi
exec "$PY" -u scripts/planning_batch.py check
