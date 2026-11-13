#!/usr/bin/env python3
"""
follow_face.py -- real follow-me: D455 colour stream -> YuNet face detection
-> gimbald (pan/tilt) over its UNIX socket.

The camera rides on the gimbal, so this is a closed loop:

    face bearing in image  = atan((cx - ppx) / fx), atan((cy - ppy) / fy)
    target pose            = gimbal pose at frame time - face bearing
    command                = pose + GAIN * (target - pose), step-limited

and the face re-centres as the head turns. All limits are enforced by
gimbald from calibration.json; this script never talks to the servos itself.

Needs gimbald running with --allow-move.

Pause / continue:
  keys in the camera window   p = pause   c = continue   space = toggle
                              h = home (park + pause)    q = quit
  from any terminal           python3 follow_ctl.py pause | resume | status | park
While paused the head holds still (no commands are sent) but detection keeps
running, so "continue" picks the face straight back up.

    python3 follow_face.py
    python3 follow_face.py --paused                 # start paused
    python3 follow_face.py --no-display --lost-park 10
"""
import argparse
import json
import math
import os
import socketserver
import sys
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "a2-gimbal-kit"))
from gimbal_client import GimbalClient, DEFAULT_SOCKET_PATH  # noqa: E402

FACE_MODEL = os.path.join(HERE, "face_detection_yunet.onnx")
CONTROL_SOCKET_PATH = "/tmp/a2_follow.sock"


class FollowState:
    """Shared between the tracking loop and the control socket thread."""

    def __init__(self, paused):
        self.lock = threading.Lock()
        self.paused = paused
        self.park_requested = False
        self.info = {}

    def set_paused(self, paused, why):
        with self.lock:
            changed = self.paused != paused
            self.paused = paused
        if changed:
            print(f"tracking {'PAUSED' if paused else 'RESUMED'} ({why})", flush=True)

    def snapshot(self):
        with self.lock:
            return {"paused": self.paused, **self.info}


def start_control_server(state, path):
    """Local-only UNIX socket: one word or {"cmd": ...} per line, one JSON reply."""

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                text = line.decode(errors="replace").strip()
                if not text:
                    continue
                try:
                    cmd = json.loads(text).get("cmd") if text.startswith("{") else text
                except (json.JSONDecodeError, AttributeError):
                    cmd = None
                cmd = {"continue": "resume", "home": "park"}.get(cmd, cmd)
                if cmd == "pause":
                    state.set_paused(True, "control socket")
                elif cmd == "resume":
                    state.set_paused(False, "control socket")
                elif cmd == "park":
                    with state.lock:
                        state.park_requested = True
                    state.set_paused(True, "park via control socket")
                elif cmd != "status":
                    self.wfile.write((json.dumps({"ok": False, "error": f"unknown cmd {text!r}; "
                                                  "use pause/resume/status/park"}) + "\n").encode())
                    continue
                self.wfile.write((json.dumps({"ok": True, **state.snapshot()}) + "\n").encode())

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    if os.path.exists(path):
        os.remove(path)  # stale socket from a previous run
    old = os.umask(0o177)  # 0600: local user only
    try:
        srv = Server(path, Handler)
    finally:
        os.umask(old)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def pick_face(faces, last_center):
    """Stay on the face we were following; otherwise take the largest."""
    if last_center is not None:
        best = min(faces, key=lambda f: math.hypot(f[0] + f[2] / 2 - last_center[0],
                                                   f[1] + f[3] / 2 - last_center[1]))
        if math.hypot(best[0] + best[2] / 2 - last_center[0],
                      best[1] + best[3] / 2 - last_center[1]) < 1.5 * max(best[2], best[3]):
            return best
    return max(faces, key=lambda f: f[2] * f[3])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--socket", default=DEFAULT_SOCKET_PATH)
    ap.add_argument("--gain", type=float, default=0.5,
                    help="fraction of the angular error corrected per frame (default 0.5)")
    ap.add_argument("--deadband", type=float, default=2.0,
                    help="ignore errors smaller than this, degrees (default 2)")
    ap.add_argument("--max-step", type=float, default=8.0,
                    help="largest correction per frame, degrees (default 8)")
    ap.add_argument("--score", type=float, default=0.75, help="face detector threshold")
    ap.add_argument("--lost-park", type=float, default=0.0,
                    help="park after this many seconds without a face (0 = hold, default)")
    ap.add_argument("--park-on-exit", action="store_true")
    ap.add_argument("--paused", action="store_true", help="start paused (resume with c / follow_ctl.py)")
    ap.add_argument("--control-socket", default=CONTROL_SOCKET_PATH)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--height", type=int, default=480)
    ns = ap.parse_args()

    try:
        gimbal = GimbalClient(ns.socket)
    except (FileNotFoundError, ConnectionRefusedError):
        sys.exit(f"gimbald is not running (no socket at {ns.socket}). "
                 "Start it with: python3 a2-gimbal-kit/gimbald.py --allow-move")
    try:  # refuse to run twice: two trackers would fight over the gimbal and camera
        probe = GimbalClient(ns.control_socket, timeout=0.5)
        probe.close()
        sys.exit(f"follow_face is already running (control socket {ns.control_socket})")
    except (FileNotFoundError, ConnectionRefusedError):
        pass
    st = gimbal.send({"cmd": "status"})
    if not st.get("ok") or not st.get("allow_move") or not st.get("calibrated"):
        sys.exit(f"gimbald must be calibrated and started with --allow-move (status: {st})")

    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, ns.width, ns.height, rs.format.bgr8, 30)
    try:
        profile = pipe.start(cfg)
    except RuntimeError as exc:
        sys.exit(f"could not start the RealSense colour stream ({exc}). "
                 "Is another program holding the camera?")
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    print(f"D455 colour {intr.width}x{intr.height}, FOV "
          f"{math.degrees(2 * math.atan(intr.width / 2 / intr.fx)):.1f} x "
          f"{math.degrees(2 * math.atan(intr.height / 2 / intr.fy)):.1f} deg", flush=True)

    detector = cv2.FaceDetectorYN_create(FACE_MODEL, "", (intr.width, intr.height),
                                         score_threshold=ns.score)

    last_center = None
    last_seen = time.time()
    parked_for_loss = False
    state = FollowState(paused=ns.paused)
    ctl = start_control_server(state, ns.control_socket)
    print(f"control: python3 follow_ctl.py pause|resume|status|park  (socket {ns.control_socket})"
          + ("  -- starting PAUSED" if ns.paused else ""), flush=True)
    frames = locks = cmds = 0
    t_log = time.time()

    try:
        while True:
            fs = pipe.wait_for_frames(1000)
            color = fs.get_color_frame()
            if not color:
                continue
            frame = np.asanyarray(color.get_data()).copy()
            pose = gimbal.send({"cmd": "pose"})  # gimbal pose as close to frame time as we can get
            if not pose.get("ok"):
                print(f"pose failed: {pose}", flush=True)
                continue
            _, faces = detector.detect(frame)
            frames += 1
            with state.lock:
                paused = state.paused
                do_park, state.park_requested = state.park_requested, False
            if do_park:
                gimbal.send({"cmd": "park"})

            status, colour = "SEARCHING", (0, 0, 255)
            if faces is not None and len(faces) > 0:
                locks += 1
                last_seen = time.time()
                parked_for_loss = False
                fx, fy, fw, fh = pick_face(faces, last_center)[:4]
                cx, cy = fx + fw / 2.0, fy + fh / 2.0
                last_center = (cx, cy)
                # + err_pan = face is right of centre; + err_tilt = face is below centre
                err_pan = math.degrees(math.atan((cx - intr.ppx) / intr.fx))
                err_tilt = math.degrees(math.atan((cy - intr.ppy) / intr.fy))
                status, colour = "LOCKED", (0, 255, 0)
                if not paused and (abs(err_pan) > ns.deadband or abs(err_tilt) > ns.deadband):
                    # gimbald convention: + pan = left, + tilt = up
                    dpan = -ns.gain * err_pan if abs(err_pan) > ns.deadband else 0.0
                    dtilt = -ns.gain * err_tilt if abs(err_tilt) > ns.deadband else 0.0
                    dpan = max(-ns.max_step, min(ns.max_step, dpan))
                    dtilt = max(-ns.max_step, min(ns.max_step, dtilt))
                    r = gimbal.send({"cmd": "aim", "pan_deg": pose["pan_deg"] + dpan,
                                     "tilt_deg": pose["tilt_deg"] + dtilt})
                    cmds += 1
                    status = "TRACKING" + (" (at limit)" if r.get("clamped") else "")
                    if not r.get("ok"):
                        print(f"aim failed: {r}", flush=True)
                cv2.rectangle(frame, (int(fx), int(fy)), (int(fx + fw), int(fy + fh)), colour, 2)
            else:
                last_center = None
                if (ns.lost_park > 0 and not parked_for_loss and not paused
                        and time.time() - last_seen > ns.lost_park):
                    gimbal.send({"cmd": "park"})
                    parked_for_loss = True
                    print("no face -- parked", flush=True)

            if paused:
                status, colour = "PAUSED (c = continue)", (0, 200, 255)
            with state.lock:
                state.info = {"face": last_center is not None,
                              "pan_deg": pose["pan_deg"], "tilt_deg": pose["tilt_deg"]}
            if time.time() - t_log > 2.0:
                print(f"[{time.strftime('%H:%M:%S')}] {frames / (time.time() - t_log):4.1f} fps  "
                      f"lock {locks / max(1, frames):.2f}  cmds {cmds}  "
                      f"pan {pose['pan_deg']:6.1f}  tilt {pose['tilt_deg']:6.1f}", flush=True)
                frames = locks = cmds = 0
                t_log = time.time()

            if not ns.no_display:
                cv2.drawMarker(frame, (int(intr.ppx), int(intr.ppy)), (255, 255, 0),
                               cv2.MARKER_CROSS, 20, 1)
                cv2.putText(frame, f"{status}  pan {pose['pan_deg']:5.1f}  tilt {pose['tilt_deg']:5.1f}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
                cv2.imshow("follow_face (p pause, c continue, h home, q quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    state.set_paused(True, "key p")
                elif key == ord("c"):
                    state.set_paused(False, "key c")
                elif key == ord(" "):
                    state.set_paused(not paused, "space")
                elif key == ord("h"):
                    state.set_paused(True, "key h -- home")
                    gimbal.send({"cmd": "park"})
    except KeyboardInterrupt:
        pass
    finally:
        if ns.park_on_exit:
            gimbal.send({"cmd": "park"})
        pipe.stop()
        gimbal.close()
        ctl.shutdown()
        ctl.server_close()
        if os.path.exists(ns.control_socket):
            os.remove(ns.control_socket)
        cv2.destroyAllWindows()
        print("follow_face stopped (head holds its pose; park before powering down).", flush=True)


if __name__ == "__main__":
    main()
