# a2-gimbal-kit

Pan/tilt gimbal control: 2 × Dynamixel XC330-M288-T (IDs 0/1), 1 Mbaud, Protocol 2.0, CH340 adapter.

## Where this differs from the PDF manual (v1.0)

- **Python packages:** `pip install -r requirements.txt`. The kit needs `dynamixel-sdk`, not only `pyserial`.
- **The servos are in Extended Position mode (4, multi-turn).** The firmware ignores its position-limit registers in this mode, and positions are signed and can leave 0..4095. The software clamp from `calibration.json` is the only end-stop protection.
- **Calibration is guided and timed.** You don't press Enter. The script works out pan/tilt IDs and signs from your movements, keeps 3° back from each stop, and writes `calibration.json` itself.
- **gimbald caps servo speed and acceleration** (`--profile-velocity 100` ≈ 137°/s, `--profile-accel 30`) before torque comes on. It enables torque holding the current pose, so the head doesn't jump.
- **Motion after `release` or the 15-minute idle release** re-enables torque in place. Before, moves silently did nothing.
- **Position gains:** gimbald sets I=300 at startup (`--pos-i`; P stays at the factory 1100). Without it the tilt sagged up to 2.4° under gravity; with it the mean step error is 0.24°. The setting lives in RAM, so it resets at power-off and gimbald sets it again on every start.
- **New command:** `{"cmd":"pose"}` returns positions only. It's fast, for tracking loops.
- **New command:** `{"cmd":"aim","pan_deg":10,"tilt_deg":-5}` gives absolute degrees from level/forward (+pan = left, +tilt = up).
- **`gimbal_client.py`** replaces socat. It also offers a persistent-connection `GimbalClient` class for tracking loops.
- `gimbal_dxl.py scan --all-baud` now exists.

## Steps

```bash
source ~/a2gimbal_venv/bin/activate
python3 gimbal_dxl.py info              # both ids, model 1240, torque off, no hw errors
python3 gimbal_calibrate.py             # follow the on-screen prompts (7 s per step)
python3 gimbald.py                      # read-only: check status first
python3 gimbal_client.py status
python3 gimbald.py --allow-move         # then, hand near the head:
python3 gimbal_client.py look left 5    # must turn LEFT; if it turns right, recalibrate
python3 gimbal_client.py park
```

## Face tracking

`../follow_face.py` takes the D455 colour stream (848×480, about 90° wide), runs YuNet face detection, and sends `aim` commands to gimbald. It's a closed loop: the camera rides on the gimbal.

```bash
python3 gimbald.py --allow-move &       # one terminal
python3 ../follow_face.py               # window keys: p pause, c continue, space toggle, h home, q quit
python3 ../follow_ctl.py pause          # from any terminal: pause | resume (continue) | status | park (home)
python3 ../follow_face.py --no-display --lost-park 10   # headless, park after 10 s with no face
```
Tuning flags: `--gain 0.5`, `--deadband 2` (degrees), `--max-step 8` (degrees per frame). Pan travel is about ±45°. At the limit the overlay shows "(at limit)".
