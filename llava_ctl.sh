#!/usr/bin/env bash
# llava_ctl.sh -- pause / un-pause LLaVA's spoken object descriptions.
#
#   ./llava_ctl.sh pause      # stop describing anything (camera, YOLO, gimbal keep running)
#   ./llava_ctl.sh unpause    # start describing again   (alias: resume)
#   ./llava_ctl.sh status
#
# Uses the Astro_dog vision live view's own narration switch
# (identity_live.py, POST /narration). Pausing stops only the narrator
# process; the LLaVA model server (:8080), the live view, the face-follow
# gimbal and the voice conversation are not touched. The live view resets to
# narration ON when it is restarted.
set -u
URL="${LLAVA_VIEW_URL:-http://127.0.0.1:8099}/narration"

set_enabled() {
  out=$(curl -s -m 10 -X POST -H 'Content-Type: application/json' -d "{\"enabled\": $1}" "$URL") \
    || { echo "vision live view is not running (nothing at $URL)"; exit 1; }
  case "$out" in
    *'"enabled": true'*)  echo "LLaVA descriptions: ON" ;;
    *'"enabled": false'*) echo "LLaVA descriptions: PAUSED" ;;
    *) echo "unexpected reply: $out"; exit 1 ;;
  esac
}

case "${1:-status}" in
  pause|stop|off)          set_enabled false ;;
  unpause|resume|on|start) set_enabled true ;;
  status)
    out=$(curl -s -m 5 "$URL") || { echo "vision live view is not running (nothing at $URL)"; exit 1; }
    case "$out" in
      *'"enabled": true'*)  echo "LLaVA descriptions: ON" ;;
      *'"enabled": false'*) echo "LLaVA descriptions: PAUSED" ;;
      *) echo "unexpected reply: $out"; exit 1 ;;
    esac ;;
  *) echo "usage: $0 pause|unpause|status"; exit 2 ;;
esac
