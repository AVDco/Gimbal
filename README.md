# Camera Follow-Me Gimbal

A RealSense D455 on a two-servo pan/tilt gimbal (2 × Dynamixel XC330-M288-T) that keeps a face centred. Hardware follows the *A2 Camera Upgrade* manual (`A2_Camera_Upgrade_Manual.pdf`). It currently runs on the PC UnitBot-01, with both devices plugged in by USB.

## Status: working (verified 2026-11-13)
- **Calibrated:** pan = servo id 1, tilt = servo id 0. Directions were confirmed by hand. See `a2-gimbal-kit/calibration.json`.
- **Accuracy:** gains tuned to I=300, giving a mean step error of 0.24°.
- **Face tracking:** 30 fps with lock on every frame, plus pause and continue.

## Quick start
```bash
source ~/a2gimbal_venv/bin/activate      # first time: pip install -r requirements.txt
./run_follow.sh                          # starts gimbald + the face tracker
```
| Window key | Action |
|---|---|
| `p` | pause |
| `c` | continue |
| `space` | toggle pause |
| `h` | home (park + pause) |
| `q` | quit |

### Follow only one person, and distance
```bash
python3 enroll_face.py sherwin           # once: ~20 s looking at the camera (stop the tracker first)
./run_follow.sh --person sherwin         # ignores every other face
./run_follow.sh --max-distance 3         # ignore faces farther than 3 m (works with or without --person)
python3 enroll_face.py --list            # / --forget NAME
```
Every face shows its distance from the D455 depth stream. By default the tracker follows any detected face. With `--person`, it follows only that enrolled identity; other faces are drawn grey with their match score. The target locks on at a match score of 0.4 or more (`--threshold`) and stays locked down to 0.3 (`--keep-threshold`). After three failed re-checks in a row it lets go.

In the full rig, set `RIG_PERSON=any` (or empty) to follow any face:
```bash
RIG_PERSON=any RIG_FOLLOW_ARGS="--aim-eyes" ./rig.sh restart follow
```

To aim at the midpoint of the eyes instead of the face-box centre:
```bash
./run_follow.sh --person sherwin --aim-eyes
# or, in the full rig:
RIG_FOLLOW_ARGS="--aim-eyes" ./rig.sh start follow
```
This uses YuNet's eye landmarks and falls back to the face-box centre if landmarks are unavailable. It aims at eye *position*, not gaze direction.

### Unknown faces: ask, label, and enroll
When `rig.sh start follow` runs, `unknown_person_enroll.py` watches the same shared frames. If one face is visible and its ArcFace embedding does not match anyone in `face_gallery.db`, it collects a few views, then injects `hello` into voice_commander. The robot asks through its normal voice path:

> Hello! What is your name?

The spoken name is handled by voice_commander's existing name capture. The watcher ducks LLaVA's spoken descriptions for **every** voice_commander reply: it pauses on the `[tts]` start line and resumes only after `[tts] local playback done`, so narration cannot overlap the name prompt, the confirmation, or the follow-up greeting. If narration was already paused manually, it stays paused. It also waits at least 180 s between prompts (`--ask-cooldown`) so two unknown faces cannot be asked back-to-back. By default the watcher auto-sends the final `yes` to `"Did you say X?"`, so one spoken answer is enough; use `RIG_ENROLL_ARGS="--require-confirmation"` to make the person say `yes` out loud. Once voice_commander logs `[name] adopted: X`, the collected views are saved as `x` in:

- `face_gallery.db` here (used by `follow_face.py --person x`)
- `~/aidyn/Astro_dog/vision/face_gallery.db` (used by the live view)

The live view snapshots its gallery at startup, so run `./rig.sh restart vision` to see the new label there, or pass `RIG_ENROLL_ARGS="--restart-vision"` to do it automatically. Disable the whole feature with `RIG_ENROLL=0`. To try it without speaking or writing databases:

```bash
python3 unknown_person_enroll.py --dry-run
```

### Everything at once: `rig.sh`
One command starts, or stops, the gimbal + face following, the vision live view + LLaVA narration, and the voice conversation (mic: Razer Barracuda X only; all speech: Pebble V3):
```bash
./rig.sh start            # or: start follow | vision | voice
./rig.sh status
./rig.sh stop             # parks the gimbal; LLaVA :8080 and Nemotron :8081 are never stopped
```
Logs are in `logs/rig/`. `start` launches LLaVA only if nothing answers on :8080, and voice won't start unless the Barracuda is connected. Each audio stream is pinned to its device, so a headset dropout stops the mic instead of PipeWire switching it to another source. After reconnecting the headset, run `./rig.sh start voice`.

### LLaVA narration while following (shares the camera)
The D455 can only be opened by one program, so the tracker shares its frames:
```bash
./run_follow.sh --person sherwin --share-frames          # gimbal + frame server (/tmp/a2_frames.sock)
cd ~/aidyn/Astro_dog/vision && .venv/bin/python identity_live.py --camera shared --object-depth
```
Pause or un-pause the spoken descriptions at any time (camera, gimbal and conversation keep running):
```bash
./llava_ctl.sh pause      # ./llava_ctl.sh unpause   # ./llava_ctl.sh status
```
The vision live view (http://localhost:8099/) runs YOLO on the shared frames, and its object observer sends stable objects to LLaVA (llama-server :8080) and speaks the answer with Kokoro. Its `shared` camera kind lives in that repo's `camera_source.py`. The camera is moving on the gimbal, so the narrator's "moved left/right" remarks describe the view, not the object.

From another terminal:
```bash
python3 follow_ctl.py pause | continue | status | park
python3 a2-gimbal-kit/gimbal_client.py park     # before powering down
```
With torque off the camera droops onto its lower stop, so park before you power down.

## Files
| Path | What it is |
|---|---|
| `run_follow.sh` | Starts gimbald if it's not running, then runs `follow_face.py` (extra args pass through, e.g. `--paused`) |
| `follow_face.py` | The real tracker: D455 colour stream → YuNet face detection → gimbald `aim` commands, in a closed loop |
| `enroll_face.py` | Saves a person's face for `--person` mode, in `face_gallery.db` (git-ignored, stays on this PC) |
| `unknown_person_enroll.py` | Detects an unknown face on the shared frames, asks its name via voice_commander, then enrolls it in both face galleries |
| `unknown_person_enroll_test.py` | Pure tests for name parsing, view selection, log tailing, and the mocked voice exchange |
| `face_id.py` | YuNet landmarks → ArcFace embedding (InsightFace buffalo_l, CUDA with CPU fallback) |
| `face_gallery.py`, `face_gallery_test.py` | Copied from `~/aidyn/Astro_dog/vision`: SQLite face gallery and cosine matching |
| `depth_utils.py` | `object_distance_m`, copied from Astro_dog `vision/object_depth.py` |
| `frame_share.py` | `--share-frames` server: raw colour + aligned depth for other programs (protocol in the file) |
| `rig.sh` | Start, stop or check the whole rig: follow, vision + LLaVA, voice conversation |
| `llava_ctl.sh` | Pause, un-pause or check LLaVA's spoken object descriptions (the live view's narration switch) |
| `follow_ctl.py` | Pause, continue, status or park for the running tracker, from any terminal |
| `a2-gimbal-kit/` | Servo layer: driver, calibration, `gimbald` daemon, client. See its README for commands and safety notes |
| `tools/gain_steptest.py` | Measures step response, as used to choose the servo gains |
| `face_detection_yunet.onnx` | Face detection model (OpenCV YuNet) |
| `gimbal_scene.xml`, `control_and_record.py` | MuJoCo simulation with pass/fail checks; writes `followme_gimbal_demo.mp4` and `frame_*.png` |
| `live_follow.py` | Drives the *simulated* gimbal from the real camera's face detections |
| `servo_control/servo_demo.py` | Serial terminal for Unitree J288/S288 servos. Different hardware, not used by this gimbal |
| `requirements.txt` | Exact package versions of the working environment |

## Safety notes
- **Only `gimbald` may talk to the servos.** It clamps every move to the calibrated limits, keeps 3° back from each stop, and caps speed at about 137°/s.
- **The servos are in multi-turn mode,** so they have no end stops of their own. If the mount changes, re-run `a2-gimbal-kit/gimbal_calibrate.py`.
- **Don't run anything with `sudo`.** It drops the venv, and the socket would become root-only.
