"""
live_follow.py -- drive the SIMULATED gimbal (MuJoCo) from faces seen by the
real RealSense D455.

The real camera is NOT on the simulated gimbal: it stays fixed while the sim
turns. So the face's pixel offset is a bearing in a FIXED frame, and the sim
gimbal is commanded to that absolute bearing (smoothed). (The old version
added the pixel error to the current sim angle every frame; because the real
image never re-centres, that error never shrank and the sim spun forever.)

Bearings come from the D455 colour-stream intrinsics, not hard-coded FOVs.
Press q in the camera window (or close the viewer) to quit.
"""
import math
import os
import sys
import time

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import pyrealsense2 as rs

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "gimbal_scene.xml")
FACE_MODEL = os.path.join(HERE, "face_detection_yunet.onnx")
WIDTH, HEIGHT, FPS = 848, 480, 30   # full D455 colour FOV (640x480 crops it)
SMOOTHING = 0.35                    # fraction of the way to the target per frame

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)
yaw_act = model.actuator("yaw_act").id
pitch_act = model.actuator("pitch_act").id
pitch_range = model.actuator_ctrlrange[pitch_act]

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
try:
    profile = pipe.start(cfg)
except RuntimeError as exc:
    sys.exit(f"ERROR: could not start the RealSense colour stream ({exc}). "
             "Is another program (e.g. an old live_follow.py) holding the camera?")
intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
hfov = math.degrees(2 * math.atan(intr.width / 2 / intr.fx))
vfov = math.degrees(2 * math.atan(intr.height / 2 / intr.fy))
print(f"D455 colour {intr.width}x{intr.height}, FOV {hfov:.1f} x {vfov:.1f} deg", flush=True)

face_detector = cv2.FaceDetectorYN_create(FACE_MODEL, "", (intr.width, intr.height),
                                          score_threshold=0.75)

yaw_cmd = 0.0
pitch_cmd = 0.0
data.ctrl[yaw_act] = yaw_cmd
data.ctrl[pitch_act] = pitch_cmd
mujoco.mj_forward(model, data)

last_log = time.time()
frame_count = found_count = 0

try:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        sim_wall_start = time.time()
        sim_t0 = data.time
        while viewer.is_running():
            frames = pipe.wait_for_frames(1000)
            color = frames.get_color_frame()
            if not color:
                continue
            frame = np.asanyarray(color.get_data()).copy()
            h, w = frame.shape[:2]
            _, faces = face_detector.detect(frame)

            have_target = faces is not None and len(faces) > 0
            box_color = (0, 0, 255)
            if have_target:
                found_count += 1
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])[:4]
                cx, cy = fx + fw / 2.0, fy + fh / 2.0
                # Bearing in the fixed camera frame. MuJoCo yaw + = turn left;
                # pitch + = tilt down (see gimbal_scene.xml / control_and_record.py).
                target_yaw = -math.atan((cx - intr.ppx) / intr.fx)
                target_pitch = math.atan((cy - intr.ppy) / intr.fy)
                target_pitch = float(np.clip(target_pitch, *pitch_range))
                yaw_cmd += SMOOTHING * (target_yaw - yaw_cmd)
                pitch_cmd += SMOOTHING * (target_pitch - pitch_cmd)
                data.ctrl[yaw_act] = yaw_cmd
                data.ctrl[pitch_act] = pitch_cmd
                box_color = (0, 255, 0)
                cv2.rectangle(frame, (int(fx), int(fy)), (int(fx + fw), int(fy + fh)), box_color, 2)

            cv2.drawMarker(frame, (int(intr.ppx), int(intr.ppy)), (255, 255, 0),
                           cv2.MARKER_CROSS, 20, 1)
            status = "TRACKING" if have_target else "SEARCHING (no face)"
            cv2.putText(frame, f"{status}  yaw={math.degrees(yaw_cmd):6.1f}  "
                               f"pitch={math.degrees(pitch_cmd):6.1f} deg",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
            cv2.imshow("Follow-Me Gimbal - live camera", frame)

            # Keep simulated time in step with wall time.
            target_sim_t = sim_t0 + (time.time() - sim_wall_start)
            while data.time < target_sim_t:
                mujoco.mj_step(model, data)
            viewer.sync()

            frame_count += 1
            if time.time() - last_log > 2.0:
                print(f"[{time.strftime('%H:%M:%S')}] frames={frame_count} "
                      f"face_lock_rate={found_count / max(1, frame_count):.2f} "
                      f"yaw_deg={math.degrees(yaw_cmd):6.1f} pitch_deg={math.degrees(pitch_cmd):6.1f}",
                      flush=True)
                last_log = time.time()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    pipe.stop()
    cv2.destroyAllWindows()
    print("Live follow-me session ended.", flush=True)
