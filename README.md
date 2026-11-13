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
