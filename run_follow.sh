#!/usr/bin/env bash
# run_follow.sh -- start the whole follow-me system:
#   1. gimbald --allow-move in the background (if not already running), log in logs/gimbald.log
#   2. follow_face.py in the foreground (extra args are passed through, e.g. --paused)
# When follow_face exits, gimbald keeps running and the head holds its pose.
# Before powering down:  python3 a2-gimbal-kit/gimbal_client.py park
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

VENV="${A2_GIMBAL_VENV:-$HOME/a2gimbal_venv}"
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi
mkdir -p logs

if ! python3 a2-gimbal-kit/gimbal_client.py pose >/dev/null 2>&1; then
  echo "starting gimbald (log: logs/gimbald.log)"
  nohup python3 a2-gimbal-kit/gimbald.py --allow-move >> logs/gimbald.log 2>&1 &
  for _ in $(seq 1 20); do
    python3 a2-gimbal-kit/gimbal_client.py pose >/dev/null 2>&1 && break
    sleep 0.5
  done
  python3 a2-gimbal-kit/gimbal_client.py pose >/dev/null 2>&1 || { echo "gimbald failed to start:"; tail -20 logs/gimbald.log; exit 1; }
else
  echo "gimbald already running"
fi

exec python3 follow_face.py "$@"
