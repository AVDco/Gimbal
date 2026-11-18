#!/usr/bin/env bash
# rig.sh -- start / stop the whole desktop rig in one go:
#
#   follow  gimbald + follow_face.py --share-frames (any face, D455 on the gimbal)
#           + unknown_person_enroll.py (asks an unknown face its name, then enrolls it)
#   vision  Astro_dog vision live view on the shared frames + LLaVA narration
#           (http://localhost:8099/, pause it with ./llava_ctl.sh pause)
#   voice   conversation brain: whisper :8083 -> voice_commander -> Qwen :8082
#           -> Kokoro :8880. Mic = Razer Barracuda X (BT) ONLY,
#           every voice output (brain + LLaVA) = Pebble V3. Motion DISABLED.
#
#   ./rig.sh start [follow|vision|voice|all]     (default all)
#   ./rig.sh stop  [follow|vision|voice|all]     (stop follow parks the gimbal first)
#   ./rig.sh restart [part]
#   ./rig.sh status
#
# Logs: logs/rig/*.log in this folder.
#
# Never touched by stop: the LLaVA llama-server (:8080) and Nemotron (:8081).
# start launches LLaVA only if nothing answers on :8080 (e.g. after a reboot).
# Unlike ~/asr/desktop_brain.sh stop, nothing here pkills every llama-server.
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LOG="$HERE/logs/rig"
mkdir -p "$LOG"

VENV_PY="$HOME/a2gimbal_venv/bin/python3"
VISION="$HOME/aidyn/Astro_dog/vision"
ASTRODOG="$HOME/AstroDog/Astro_dog"
LLAMA="$HOME/llama.cpp/build-gpu/bin/llama-server"
CUDA_LIB="/usr/local/cuda-13.4/lib64"
PERSON="${RIG_PERSON-sherwin}"   # RIG_PERSON="" or "any" follows any detected face
[ "$PERSON" = any ] && PERSON=""
read -r -a FOLLOW_EXTRA <<< "${RIG_FOLLOW_ARGS:-}"   # e.g. RIG_FOLLOW_ARGS="--aim-eyes"
ENROLL="${RIG_ENROLL:-1}"                # RIG_ENROLL=0 disables auto name+enroll
read -r -a ENROLL_EXTRA <<< "${RIG_ENROLL_ARGS:-}"
MIC_NODE="bluez_input.44:5E:CD:6A:A3:60"   # Razer Barracuda X (BT) microphone
SPEAKER_NODE="alsa_output.usb-Creative_Technology_Ltd_Pebble_V3_0123456789AB-01.iec958-stereo"
FRAME_SOCK=/tmp/a2_frames.sock
# Pin each audio stream to its device: if the device is missing or disappears
# (headset off / out of range), the stream fails instead of PipeWire moving it.
# Without this, a Barracuda disconnect silently re-routed the mic bridge to the
# Pebble's monitor -- the brain then "heard" its own speaker.
PW_STRICT='{ node.dont-fallback=true node.dont-reconnect=true node.dont-move=true }'

# Anchored on the program itself so a shell whose command line merely mentions
# the name (e.g. "bash -c '... whisper-server ...'") never matches.
P_GIMBALD='^\S*python\S* \S*gimbald\.py '
P_FOLLOW='^\S*python\S* (-u )?\S*follow_face\.py'
P_ENROLL='^\S*python\S* (-u )?\S*unknown_person_enroll\.py'
P_VISION='^\S*python\S* (-u )?\S*identity_live\.py'
P_WHISPER='^\S*whisper-server '
P_QWEN='^\S*llama-server .*--port 8082'
P_LLAVA='^\S*llama-server .*--port 8080'
P_KOKORO='^\S*python\S* server\.py --host 127\.0\.0\.1 --port 8880'
P_VC='^\S*voice_commander '
P_BRIDGE='^\S*python\S* \S*bridge\.py --device pipewire'

export CUDA_VISIBLE_DEVICES=0                    # Quadro RTX 8000; Nemotron owns GPU 1
export LD_LIBRARY_PATH="$CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

pids() { pgrep -f "$1"; }
running() { pgrep -f "$1" >/dev/null; }
http_ok() { [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' "$1" 2>/dev/null)" = 200 ]; }
node_present() { pw-cli ls Node 2>/dev/null | grep -qF "node.name = \"$1\""; }

wait_for() {  # wait_for SECONDS DESCRIPTION COMMAND...
  local secs=$1 what=$2; shift 2
  for _ in $(seq 1 "$secs"); do "$@" && return 0; sleep 1; done
  echo "  !! $what not ready after ${secs}s"; return 1
}

launch() {  # launch NAME COMMAND... -- detached, logged to logs/rig/NAME.log
  local name=$1; shift
  setsid nohup "$@" </dev/null >>"$LOG/$name.log" 2>&1 &
}

# Stop by signal, wait, then SIGKILL anything left. Python parts get SIGINT so
# their finally-blocks run (camera released, frame socket removed, narrator stopped).
halt() {  # halt LABEL PATTERN SIGNAL
  local label=$1 pat=$2 sig=$3 p
  p=$(pids "$pat") || { echo "  $label: not running"; return 0; }
  kill "-$sig" $p 2>/dev/null
  for _ in $(seq 1 10); do running "$pat" || { echo "  $label: stopped"; return 0; }; sleep 0.5; done
  kill -KILL $(pids "$pat") 2>/dev/null
  echo "  $label: killed (did not exit on SIG$sig)"
}

# ---------------------------------------------------------------- follow
start_follow() {
  echo "follow:"
  if running "$P_GIMBALD"; then echo "  gimbald already running"
  else
    (cd "$HERE/a2-gimbal-kit" && launch gimbald "$VENV_PY" gimbald.py --allow-move --pos-i 300)
    wait_for 15 gimbald "$VENV_PY" "$HERE/a2-gimbal-kit/gimbal_client.py" pose >/dev/null 2>&1 \
      && echo "  gimbald started" || { tail -5 "$LOG/gimbald.log"; return 1; }
  fi
  if running "$P_FOLLOW"; then echo "  follow_face already running"
  else
    local display=() person_arg=()
    [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && display=(--no-display)
    [ -n "$PERSON" ] && person_arg=(--person "$PERSON")
    (cd "$HERE" && launch follow "$VENV_PY" -u follow_face.py "${person_arg[@]}" --share-frames \
      "${FOLLOW_EXTRA[@]}" "${display[@]}")
    wait_for 30 "follow_face frame share" test -S "$FRAME_SOCK" \
      && echo "  follow_face started (following '${PERSON:-any person}', sharing frames)" \
      || { tail -5 "$LOG/follow.log"; return 1; }
  fi

  case "$ENROLL" in
    0|no|false|off)
      echo "  unknown-person enrollment disabled (RIG_ENROLL=$ENROLL)"; return 0 ;;
  esac
  if running "$P_ENROLL"; then echo "  unknown-person enrollment already running"
  else
    (cd "$HERE" && launch enroll "$VENV_PY" -u unknown_person_enroll.py "${ENROLL_EXTRA[@]}")
    sleep 1
    running "$P_ENROLL" \
      && echo "  unknown-person enrollment armed" \
      || { echo "  !! unknown-person enrollment failed to start"; tail -5 "$LOG/enroll.log"; }
  fi
}

stop_follow() {
  echo "follow:"
  if running "$P_GIMBALD"; then
    "$VENV_PY" "$HERE/a2-gimbal-kit/gimbal_client.py" park >/dev/null 2>&1 \
      && echo "  gimbal parked" || echo "  !! park failed -- park by hand before power-down"
  fi
  halt "unknown-person enrollment" "$P_ENROLL" TERM
  halt follow_face "$P_FOLLOW" INT
  halt gimbald "$P_GIMBALD" INT
}

# ---------------------------------------------------------------- vision
start_vision() {
  echo "vision:"
  if http_ok http://127.0.0.1:8080/health; then echo "  LLaVA :8080 already up"
  elif running "$P_LLAVA"; then echo "  LLaVA :8080 is starting"
  else
    launch llava "$LLAMA" --model "$HOME/models/llava-7b/model.gguf" \
      --mmproj "$HOME/models/llava-7b/mmproj.gguf" --alias llava:7b --n-gpu-layers 999 \
      --ctx-size 8192 --flash-attn on --parallel 1 --host 127.0.0.1 --port 8080
    echo "  LLaVA :8080 started (it was not running)"
  fi
  if running "$P_VISION"; then echo "  live view already running"; return 0; fi
  [ -S "$FRAME_SOCK" ] || { echo "  !! no shared frames ($FRAME_SOCK) -- start follow first"; return 1; }
  # Narration speaks through PipeWire's default sink -> pin it to the Pebble.
  (cd "$VISION" && PIPEWIRE_NODE="$SPEAKER_NODE" PIPEWIRE_PROPS="$PW_STRICT" launch vision .venv/bin/python -u identity_live.py --camera shared --object-depth)
  wait_for 60 "live view :8099" http_ok http://127.0.0.1:8099/narration \
    && echo "  live view started: http://localhost:8099/ (narration ON; ./llava_ctl.sh pause)" \
    || { tail -5 "$LOG/vision.log"; return 1; }
}

stop_vision() {
  echo "vision:"
  halt "live view + narrator" "$P_VISION" TERM   # identity_live turns SIGTERM into a clean exit
  echo "  LLaVA :8080 left running"
}

# ---------------------------------------------------------------- voice
start_voice() {
  echo "voice:"
  node_present "$MIC_NODE" || { echo "  !! Barracuda mic ($MIC_NODE) not found -- connect the headset. Not starting (refusing to fall back to another mic)."; return 1; }
  node_present "$SPEAKER_NODE" || { echo "  !! Pebble V3 speaker not found. Not starting."; return 1; }

  if running "$P_WHISPER"; then echo "  whisper already running"
  else launch whisper "$HOME/.unsloth/whisper.cpp/build/bin/whisper-server" \
         -m "$HOME/asr/models/ggml-large-v3-turbo.bin" --host 127.0.0.1 --port 8083 -t 6
  fi
  if running "$P_QWEN"; then echo "  Qwen :8082 already running"
  else launch qwen "$LLAMA" -m "$HOME/models/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf" \
         --host 127.0.0.1 --port 8082 -c 4096 -ngl 99 -t 6
  fi
  if running "$P_KOKORO"; then echo "  Kokoro already running"
  else (cd "$HOME/kokoro" && launch kokoro .venv/bin/python server.py --host 127.0.0.1 --port 8880 \
         --model-dir "$HOME/kokoro/models" --loudness-lufs -14)
  fi
  wait_for 90 "whisper :8083" http_ok http://127.0.0.1:8083/ || return 1
  wait_for 90 "Qwen :8082" http_ok http://127.0.0.1:8082/health || return 1
  wait_for 90 "Kokoro :8880" http_ok http://127.0.0.1:8880/health || return 1
  echo "  whisper / Qwen / Kokoro up"

  if pgrep -x voice_commander >/dev/null; then echo "  voice_commander already running"
  else
    (cd "$ASTRODOG/voice_commander" && \
      PIPEWIRE_NODE="$SPEAKER_NODE" PIPEWIRE_PROPS="$PW_STRICT" LD_LIBRARY_PATH="$ASTRODOG/unitree_sdk2/thirdparty/lib/x86_64" \
      TZ=America/Chicago launch voice_commander stdbuf -oL -eL ./build/voice_commander \
        enp133s0 0 0 0 1 5599 127.0.0.1 5600 127.0.0.1 8082 \
        --local-audio-dev=pipewire --barge-in --kokoro-url=http://127.0.0.1:8880/v1/audio/speech)
    sleep 4
    echo "  voice_commander started (speaker: Pebble, motion DISABLED)"
  fi
  if running "$P_BRIDGE"; then echo "  mic bridge already running"
  else
    PIPEWIRE_NODE="$MIC_NODE" PIPEWIRE_PROPS="$PW_STRICT" launch bridge /usr/bin/python3 "$HOME/asr/bridge.py" --device pipewire \
      --server http://127.0.0.1:8083/inference --host 127.0.0.1 --port 5599 --send 1 \
      --duck-port 5600 --abs-floor 110 --silence-ms 400 --barge-in
    echo "  mic bridge started (mic: Barracuda only)"
  fi
}

stop_voice() {
  echo "voice:"
  halt "mic bridge" "$P_BRIDGE" TERM
  if pgrep -x voice_commander >/dev/null; then
    pkill -TERM -x voice_commander; sleep 1
    pkill -KILL -x voice_commander 2>/dev/null; echo "  voice_commander: stopped"
  else echo "  voice_commander: not running"; fi
  halt Kokoro "$P_KOKORO" TERM
  halt "Qwen :8082" "$P_QWEN" TERM
  halt whisper "$P_WHISPER" TERM
}

# ---------------------------------------------------------------- status
row() {  # row LABEL PATTERN [HEALTH_URL]
  local p; p=$(pids "$2" | head -1)
  if [ -z "$p" ]; then printf '  %-22s down\n' "$1"
  elif [ -n "${3:-}" ] && ! http_ok "$3"; then printf '  %-22s pid %-8s (not answering yet)\n' "$1" "$p"
  else printf '  %-22s pid %s\n' "$1" "$p"; fi
}

status() {
  echo "follow:"; row gimbald "$P_GIMBALD"; row follow_face "$P_FOLLOW"
  [ -S "$FRAME_SOCK" ] && echo "  frame share            $FRAME_SOCK" || echo "  frame share            none"
  case "$ENROLL" in
    0|no|false|off) echo "  unknown enroll         disabled" ;;
    *) row "unknown enroll" "$P_ENROLL" ;;
  esac
  echo "vision:"; row "LLaVA :8080" "$P_LLAVA" http://127.0.0.1:8080/health
  row "live view :8099" "$P_VISION" http://127.0.0.1:8099/narration
  running "$P_VISION" && echo "  $("$HERE/llava_ctl.sh" status 2>/dev/null)"
  echo "voice:"; row "whisper :8083" "$P_WHISPER" http://127.0.0.1:8083/
  row "Qwen :8082" "$P_QWEN" http://127.0.0.1:8082/health
  row "Kokoro :8880" "$P_KOKORO" http://127.0.0.1:8880/health
  row voice_commander '^\S*voice_commander '
  row "mic bridge" "$P_BRIDGE"
  if node_present "$MIC_NODE"; then echo "  Barracuda mic          connected"
  else echo "  Barracuda mic          NOT connected (reconnect it, then ./rig.sh start voice)"; fi
}

# ---------------------------------------------------------------- main
cmd=${1:-status}; part=${2:-all}
case "$part" in follow|vision|voice|all) ;; *) echo "unknown part '$part' (follow|vision|voice|all)"; exit 2 ;; esac
do_start() { case "$part" in all) start_follow && start_vision; start_voice ;; *) "start_$part" ;; esac; }
do_stop()  { case "$part" in all) stop_voice; stop_vision; stop_follow ;; *) "stop_$part" ;; esac; }
case "$cmd" in
  start)   do_start ;;
  stop)    do_stop ;;
  restart) do_stop; sleep 2; do_start ;;
  status)  status ;;
  *) echo "usage: $0 start|stop|restart|status [follow|vision|voice|all]"; exit 2 ;;
esac
