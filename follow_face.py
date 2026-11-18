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
    python3 follow_face.py --person sherwin         # follow only an enrolled face
    python3 follow_face.py --aim-eyes               # centre on the eyes instead of the face box
    python3 follow_face.py --max-distance 3         # ignore faces farther than 3 m
    python3 follow_face.py --share-frames           # also serve raw frames (frame_share.py)

Identity: enroll once with enroll_face.py NAME, then --person NAME locks only
onto that face (ArcFace match >= --threshold) and ignores everyone else.
Distance: the D455 depth stream is aligned to colour and each face's distance
is shown; --max-distance skips far faces (posters, people in the background).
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
sys.path.insert(0, HERE)
from depth_utils import object_distance_m  # noqa: E402
from face_gallery import Gallery, best_match  # noqa: E402
from frame_share import FrameServer, DEFAULT_PATH as FRAME_SOCKET_PATH  # noqa: E402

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


def _center(f):
    return f[0] + f[2] / 2.0, f[1] + f[3] / 2.0


def nearest_to(faces, idxs, last_center):
    """Index (from idxs) of the face continuing the current track, or None if all jumped too far."""
    if last_center is None or not idxs:
        return None
    best = min(idxs, key=lambda i: math.dist(_center(faces[i]), last_center))
    f = faces[best]
    return best if math.dist(_center(f), last_center) < 1.5 * max(f[2], f[3]) else None


class TargetSelector:
    """
    Decides which detected face (if any) the gimbal follows.

    Without --person: stay on the face being followed, else take the largest.
    With --person NAME: lock only onto a face whose ArcFace embedding matches
    NAME's enrolled views (cosine >= threshold). Once locked, the track is
    followed frame to frame by position and re-verified every few frames with
    a slightly looser keep-threshold (head turns lower the score); three
    failed re-checks in a row drop the lock. Faces farther than
    --max-distance (when depth is known) are never chosen.
    """

    RECHECK_EVERY = 3     # frames between identity re-checks while locked
    MAX_FAILS = 3         # consecutive failed re-checks before dropping the lock
    MAX_CANDIDATES = 5    # faces embedded per frame when searching

    def __init__(self, person=None, views=None, recognizer=None, threshold=0.4,
                 keep_threshold=0.3, max_distance=0.0):
        self.person = person
        self.views = views or []
        self.rec = recognizer
        self.threshold = threshold
        self.keep_threshold = keep_threshold
        self.max_distance = max_distance
        self.last_center = None
        self.score = None
        self.fails = 0
        self.frame_no = 0

    def _score(self, frame, face):
        _, s = best_match(self.rec.embed(frame, face), self.views, threshold=1.1)
        return s

    def reset(self):
        self.last_center, self.score, self.fails = None, None, 0

    def select(self, frame, faces, distances):
        """Returns (target_face_or_None, labels) where labels[i] annotates faces[i]."""
        self.frame_no += 1
        labels = [""] * len(faces)
        cand = []
        for i, f in enumerate(faces):
            d = distances[i]
            if self.max_distance > 0 and d is not None and d > self.max_distance:
                labels[i] = "too far"
            else:
                cand.append(i)
        if not cand:
            self.reset()
            return None, labels

        if not self.person:
            idx = nearest_to(faces, cand, self.last_center)
            if idx is None:
                idx = max(cand, key=lambda i: faces[i][2] * faces[i][3])
            self.last_center = _center(faces[idx])
            return faces[idx], labels

        # --- identity mode ---
        if self.last_center is not None:
            idx = nearest_to(faces, cand, self.last_center)
            if idx is None:
                self.reset()
            else:
                track = faces[idx]
                if self.frame_no % self.RECHECK_EVERY == 0:
                    self.score = self._score(frame, track)
                    self.fails = 0 if self.score >= self.keep_threshold else self.fails + 1
                if self.fails >= self.MAX_FAILS:
                    labels[idx] = f"not {self.person} {self.score:.2f}"
                    self.reset()
                else:
                    self.last_center = _center(track)
                    labels[idx] = f"{self.person} {self.score:.2f}"
                    return track, labels

        # searching: embed the largest few candidates, lock onto the best match
        best_i, best_s = None, -1.0
        for i in sorted(cand, key=lambda i: -faces[i][2] * faces[i][3])[:self.MAX_CANDIDATES]:
            s = self._score(frame, faces[i])
            labels[i] = f"? {s:.2f}"
            if s > best_s:
                best_i, best_s = i, s
        if best_i is not None and best_s >= self.threshold:
            self.last_center, self.score, self.fails = _center(faces[best_i]), best_s, 0
            labels[best_i] = f"{self.person} {best_s:.2f}"
            return faces[best_i], labels
        return None, labels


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
    ap.add_argument("--person", help="follow only this enrolled name (see enroll_face.py)")
    ap.add_argument("--threshold", type=float, default=0.4,
                    help="identity match needed to lock on (cosine, default 0.4)")
    ap.add_argument("--keep-threshold", type=float, default=0.3,
                    help="identity match needed to stay locked (default 0.3)")
    ap.add_argument("--gallery", default=os.path.join(HERE, "face_gallery.db"))
    ap.add_argument("--max-distance", type=float, default=0.0,
                    help="ignore faces farther than this, metres (0 = no limit)")
    ap.add_argument("--no-depth", action="store_true", help="colour only: no distances")
    ap.add_argument("--aim-eyes", action="store_true",
                    help="aim at the midpoint of YuNet's two eye landmarks instead of the "
                         "face-box centre (still detects faces normally)")
    ap.add_argument("--share-frames", nargs="?", const=FRAME_SOCKET_PATH, default=None,
                    metavar="SOCKET",
                    help="publish raw colour+depth frames for other programs (e.g. the "
                         f"Astro_dog vision live view with --camera shared); default {FRAME_SOCKET_PATH}")
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--height", type=int, default=480)
    ns = ap.parse_args()
    if ns.max_distance > 0 and ns.no_depth:
        ap.error("--max-distance needs depth; drop --no-depth")

    views, recognizer = [], None
    if ns.person:
        ns.person = ns.person.strip().lower()
        g = Gallery(ns.gallery)
        try:
            views = [(n, e) for n, e in g.all() if n == ns.person]
            known = g.names()
        finally:
            g.close()
        if not views:
            sys.exit(f"'{ns.person}' is not enrolled in {ns.gallery} (known: {known or 'nobody'}). "
                     f"Run: python3 enroll_face.py {ns.person}")
        from face_id import FaceRecognizer
        recognizer = FaceRecognizer()
        print(f"identity: following only '{ns.person}' ({len(views)} enrolled views, "
              f"ArcFace on {recognizer.device})", flush=True)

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
    if not ns.no_depth:
        cfg.enable_stream(rs.stream.depth, ns.width, ns.height, rs.format.z16, 30)
    try:
        profile = pipe.start(cfg)
    except RuntimeError as exc:
        sys.exit(f"could not start the RealSense stream ({exc}). "
                 "Is another program holding the camera?")
    align = None if ns.no_depth else rs.align(rs.stream.color)
    depth_scale = (None if ns.no_depth else
                   profile.get_device().first_depth_sensor().get_depth_scale())
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    print(f"D455 colour {intr.width}x{intr.height}, FOV "
          f"{math.degrees(2 * math.atan(intr.width / 2 / intr.fx)):.1f} x "
          f"{math.degrees(2 * math.atan(intr.height / 2 / intr.fy)):.1f} deg", flush=True)

    sharer = None
    if ns.share_frames:
        sharer = FrameServer(ns.share_frames,
                             {"fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy},
                             depth_scale)
        print(f"sharing frames on {ns.share_frames}", flush=True)

    detector = cv2.FaceDetectorYN_create(FACE_MODEL, "", (intr.width, intr.height),
                                         score_threshold=ns.score)

    selector = TargetSelector(ns.person, views, recognizer, ns.threshold,
                              ns.keep_threshold, ns.max_distance)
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
            if align is not None:
                fs = align.process(fs)
            color = fs.get_color_frame()
            if not color:
                continue
            frame = np.asanyarray(color.get_data()).copy()
            depth_frame = fs.get_depth_frame() if align is not None else None
            depth = np.asanyarray(depth_frame.get_data()) if depth_frame else None
            if sharer is not None:  # before any overlay is drawn on `frame`
                sharer.publish(frame.copy(), depth.copy() if depth is not None else None)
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

            faces = [] if faces is None else list(faces)
            distances = [object_distance_m(depth, (f[0], f[1], f[0] + f[2], f[1] + f[3]), depth_scale)
                         if depth is not None else None for f in faces]
            target, labels = selector.select(frame, faces, distances)
            target_dist = None

            status, colour = "SEARCHING", (0, 0, 255)
            if faces and target is None and ns.person:
                status = f"SEARCHING for {ns.person}"
            for f, label, d in zip(faces, labels, distances):
                if f is target:
                    continue
                x, y, w, h = map(int, f[:4])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (150, 150, 150), 1)
                text = " ".join(t for t in (label, f"{d:.1f}m" if d else "") if t)
                if text:
                    cv2.putText(frame, text, (x, max(12, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (150, 150, 150), 1)
            if target is not None:
                locks += 1
                last_seen = time.time()
                parked_for_loss = False
                target_dist = distances[next(i for i, f in enumerate(faces) if f is target)]
                fx, fy, fw, fh = target[:4]
                cx, cy = fx + fw / 2.0, fy + fh / 2.0
                aim_point = "face"
                if ns.aim_eyes and len(target) >= 12:
                    # YuNet: [x, y, w, h, right_eye_x, right_eye_y,
                    #         left_eye_x, left_eye_y, ...]
                    eye_cx = (target[4] + target[6]) / 2.0
                    eye_cy = (target[5] + target[7]) / 2.0
                    if fx <= eye_cx <= fx + fw and fy <= eye_cy <= fy + fh:
                        cx, cy = eye_cx, eye_cy
                        aim_point = "eyes"
                # + err_pan = face is right of centre; + err_tilt = face is below centre
                err_pan = math.degrees(math.atan((cx - intr.ppx) / intr.fx))
                err_tilt = math.degrees(math.atan((cy - intr.ppy) / intr.fy))
                aim_suffix = " (eyes)" if aim_point == "eyes" else ""
                status, colour = "LOCKED" + aim_suffix, (0, 255, 0)
                if not paused and (abs(err_pan) > ns.deadband or abs(err_tilt) > ns.deadband):
                    # gimbald convention: + pan = left, + tilt = up
                    dpan = -ns.gain * err_pan if abs(err_pan) > ns.deadband else 0.0
                    dtilt = -ns.gain * err_tilt if abs(err_tilt) > ns.deadband else 0.0
                    dpan = max(-ns.max_step, min(ns.max_step, dpan))
                    dtilt = max(-ns.max_step, min(ns.max_step, dtilt))
                    r = gimbal.send({"cmd": "aim", "pan_deg": pose["pan_deg"] + dpan,
                                     "tilt_deg": pose["tilt_deg"] + dtilt})
                    cmds += 1
                    status = "TRACKING" + aim_suffix + (" (at limit)" if r.get("clamped") else "")
                    if not r.get("ok"):
                        print(f"aim failed: {r}", flush=True)
                cv2.rectangle(frame, (int(fx), int(fy)), (int(fx + fw), int(fy + fh)), colour, 2)
                if aim_point == "eyes":
                    cv2.drawMarker(frame, (int(cx), int(cy)), colour,
                                   cv2.MARKER_CROSS, 10, 1)
                tag = " ".join(t for t in (labels[next(i for i, f in enumerate(faces) if f is target)],
                                           f"{target_dist:.1f}m" if target_dist else "") if t)
                if tag:
                    cv2.putText(frame, tag, (int(fx), max(14, int(fy) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
            else:
                if (ns.lost_park > 0 and not parked_for_loss and not paused
                        and time.time() - last_seen > ns.lost_park):
                    gimbal.send({"cmd": "park"})
                    parked_for_loss = True
                    print("no face -- parked", flush=True)

            if paused:
                status, colour = "PAUSED (c = continue)", (0, 200, 255)
            with state.lock:
                state.info = {"face": target is not None, "person": ns.person,
                              "score": (round(float(selector.score), 3)
                                        if ns.person and target is not None and selector.score is not None
                                        else None),
                              "distance_m": round(target_dist, 2) if target_dist else None,
                              "aim": aim_point if target is not None else None,
                              "pan_deg": pose["pan_deg"], "tilt_deg": pose["tilt_deg"]}
            if time.time() - t_log > 2.0:
                print(f"[{time.strftime('%H:%M:%S')}] {frames / (time.time() - t_log):4.1f} fps  "
                      f"lock {locks / max(1, frames):.2f}  cmds {cmds}  "
                      + (f"{ns.person} {selector.score:.2f}  " if ns.person and selector.score is not None
                         and selector.last_center is not None else "")
                      + (f"dist {target_dist:.2f}m  " if target_dist else "")
                      + f"faces {len(faces)}  "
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
        if sharer is not None:
            sharer.close()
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
