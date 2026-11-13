import math
import numpy as np
import mujoco
import imageio

MODEL_PATH = "gimbal_scene.xml"
FPS = 25
SIM_SECONDS = 12.0
TARGET_RADIUS = 1.0
TARGET_ANGSPEED = 0.35          # rad/s around the gimbal
TARGET_HEIGHT_BASE = 0.5
TARGET_HEIGHT_AMP = 0.25
TARGET_HEIGHT_FREQ = 0.15

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

yaw_act = model.actuator("yaw_act").id
pitch_act = model.actuator("pitch_act").id
pitch_range = model.actuator_ctrlrange[pitch_act]
target_mocap_id = model.body("target").mocapid[0]
pan_body_id = model.body("pan_link").id
cam_id = model.camera("gimbal_cam").id

renderer = mujoco.Renderer(model, 480, 640)
steps_per_frame = max(1, int(1.0 / (FPS * model.opt.timestep)))
total_steps = int(SIM_SECONDS / model.opt.timestep)

frames = []
errors = []       # (t, angle_error_rad)
yaw_history = []

t = 0.0
unwrapped_yaw = None
for i in range(total_steps):
    # --- drive the target along a circular + bobbing path ---
    ang = TARGET_ANGSPEED * t
    tx = TARGET_RADIUS * math.cos(ang)
    ty = TARGET_RADIUS * math.sin(ang)
    tz = TARGET_HEIGHT_BASE + TARGET_HEIGHT_AMP * math.sin(2 * math.pi * TARGET_HEIGHT_FREQ * t)
    data.mocap_pos[target_mocap_id] = [tx, ty, tz]

    # --- aim computation: pivot = current pan_link position ---
    pivot = data.xpos[pan_body_id].copy()
    d = np.array([tx, ty, tz]) - pivot
    dx, dy, dz = d
    horiz = math.hypot(dx, dy)
    raw_yaw = math.atan2(dy, dx)
    if unwrapped_yaw is None:
        unwrapped_yaw = raw_yaw
    else:
        delta = raw_yaw - (unwrapped_yaw % (2 * math.pi))
        delta = (delta + math.pi) % (2 * math.pi) - math.pi  # wrap delta to [-pi, pi]
        unwrapped_yaw += delta
    desired_yaw = unwrapped_yaw
    desired_pitch = math.atan2(-dz, horiz)
    desired_pitch = float(np.clip(desired_pitch, pitch_range[0], pitch_range[1]))

    data.ctrl[yaw_act] = desired_yaw
    data.ctrl[pitch_act] = desired_pitch

    mujoco.mj_step(model, data)
    t += model.opt.timestep

    # --- measure actual camera aim vs target direction ---
    mujoco.mj_forward(model, data)
    cam_xpos = data.cam_xpos[cam_id]
    cam_xmat = data.cam_xmat[cam_id].reshape(3, 3)
    cam_forward = -cam_xmat[:, 2]            # camera looks down its local -z
    to_target = np.array([tx, ty, tz]) - cam_xpos
    to_target_n = to_target / (np.linalg.norm(to_target) + 1e-9)
    cosang = np.clip(np.dot(cam_forward, to_target_n), -1.0, 1.0)
    ang_err = math.acos(cosang)
    errors.append((t, ang_err))
    yaw_history.append(data.qpos[model.joint("yaw_joint").qposadr[0]])

    if i % steps_per_frame == 0:
        renderer.update_scene(data, camera="external_cam")
        frames.append(renderer.render().copy())
        if i % (steps_per_frame * 25) == 0:
            print(f"t={t:5.2f}s yaw_err_deg={math.degrees(ang_err):6.2f} "
                  f"ctrl_yaw={math.degrees(desired_yaw):7.1f} ctrl_pitch={math.degrees(desired_pitch):6.1f}",
                  flush=True)

errors = np.array(errors)
yaw_history = np.array(yaw_history)

# ---- gates ----
# 1. convergence: mean angular error over the second half of the run (after settling)
half = len(errors) // 2
mean_err_second_half = float(np.degrees(errors[half:, 1].mean()))
max_err_second_half = float(np.degrees(errors[half:, 1].max()))
tracking_ok = mean_err_second_half < 8.0   # degrees

# 2. gimbal actually swept (not frozen) — yaw should cover a wide range since target orbits fully
yaw_span_deg = math.degrees(yaw_history.max() - yaw_history.min())
sweep_ok = yaw_span_deg > 120.0

# 3. frames are not black / frozen — use changed-pixel fraction (robust to a small
#    moving subject against a large uniform floor/sky, where whole-frame mean diff washes out)
frame0 = frames[0].astype(np.float32)
frame_mid = frames[len(frames) // 2].astype(np.float32)
not_black = frame0.mean() > 5 and frame_mid.mean() > 5
diff_map = np.abs(frame0 - frame_mid).max(axis=-1)
changed_fraction = float((diff_map > 10).sum()) / diff_map.size
not_frozen = changed_fraction > 0.003

print("\n==== GATE RESULTS ====")
print(f"mean_tracking_error_deg(2nd half) = {mean_err_second_half:.2f}  (threshold < 8.0)  -> {'PASS' if tracking_ok else 'FAIL'}")
print(f"max_tracking_error_deg(2nd half)  = {max_err_second_half:.2f}")
print(f"yaw_sweep_deg                     = {yaw_span_deg:.2f}  (threshold > 120)   -> {'PASS' if sweep_ok else 'FAIL'}")
print(f"frame_not_black                   = {not_black}  (mean0={frame0.mean():.1f}, mean_mid={frame_mid.mean():.1f})")
print(f"frame_not_frozen                  = {not_frozen}  (changed_pixel_fraction={changed_fraction:.4f}, threshold > 0.003)")

import os, shutil, subprocess
frame_dir = "_frames_tmp"
os.makedirs(frame_dir, exist_ok=True)
for idx, fr in enumerate(frames):
    imageio.imwrite(os.path.join(frame_dir, f"f{idx:05d}.png"), fr)

subprocess.run(
    ["ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(frame_dir, "f%05d.png"),
     "-pix_fmt", "yuv420p", "followme_gimbal_demo.mp4"],
    check=True, capture_output=True,
)
shutil.rmtree(frame_dir)

imageio.imwrite("frame_start.png", frames[0])
imageio.imwrite("frame_mid.png", frames[len(frames) // 2])
imageio.imwrite("frame_end.png", frames[-1])
print(f"\nSaved video: followme_gimbal_demo.mp4 ({len(frames)} frames, {len(frames)/FPS:.1f}s)")

overall_pass = tracking_ok and sweep_ok and not_black and not_frozen
print(f"\nOVERALL: {'PASS' if overall_pass else 'FAIL'}")
